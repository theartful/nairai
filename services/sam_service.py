import base64
import io
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel
from transformers import Sam3Model, Sam3Processor
import uvicorn


# -----------------------------------------------------------------------------
# CONFIG (set via apply_config() from CLI args before starting server)
# -----------------------------------------------------------------------------
MODEL_NAME: str = "facebook/sam3"
DEVICE_OVERRIDE: Optional[str] = None  # None = auto; "cuda" | "mps" | "cpu"


def apply_config(
    *,
    model_name: str = "facebook/sam3",
    device: Optional[str] = None,
) -> None:
    global MODEL_NAME, DEVICE_OVERRIDE
    MODEL_NAME = model_name
    DEVICE_OVERRIDE = device


# -----------------------------
# Device selection (cuda / mps / cpu)
# -----------------------------
def pick_device() -> torch.device:
    if DEVICE_OVERRIDE:
        d = torch.device(DEVICE_OVERRIDE)
        print(f"Device (from config): {DEVICE_OVERRIDE}")
        return d
    if torch.cuda.is_available():
        print("CUDA Selected..")
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        print("MPS Selected..")
        return torch.device("mps")
    print("CPU Selected..")
    return torch.device("cpu")


# Set in lifespan after apply_config() so CLI args take effect
DEVICE: Optional[torch.device] = None
USE_AMP: bool = False
DTYPE: torch.dtype = torch.float32


# -----------------------------
# IOU suppression: merge overlapping detections (box union, mask OR, score max)
# -----------------------------
def _iou_box(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Intersection-over-union of two boxes [x1, y1, x2, y2]. Returns 0 if no overlap."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    return (inter_area / union_area) if union_area > 0 else 0.0


def _should_merge_boxes(box_a: np.ndarray, box_b: np.ndarray, iou_threshold: float) -> bool:
    """
    True if the two boxes should be merged: IOU > threshold, or one box is fully
    contained in the other. (Containment gives IOU = small_area/large_area, which
    can be below threshold for a small box inside a large one.)
    """
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    if inter_area <= 0:
        return False
    # IOU above threshold → merge
    union_area = area_a + area_b - inter_area
    if union_area > 0 and (inter_area / union_area) > iou_threshold:
        return True
    # One fully contained in the other: intersection equals area of smaller box
    min_area = min(area_a, area_b)
    if min_area <= 0:
        return False
    return inter_area >= (1.0 - 1e-6) * min_area


def _suppress_and_merge_iou(
    boxes_np: np.ndarray,
    scores_np: np.ndarray,
    masks_bin: np.ndarray,
    iou_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Cluster detections by IOU > threshold, then merge each cluster:
    - box = union (min x1,y1, max x2,y2)
    - score = max(scores)
    - mask = logical OR of masks
    """
    n = len(boxes_np)
    if n == 0:
        return boxes_np, scores_np, masks_bin

    # Union-find to cluster overlapping boxes
    parent = list(range(n))

    def find(x: int) -> int:
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x: int, y: int) -> None:
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    for i in range(n):
        for j in range(i + 1, n):
            if _should_merge_boxes(boxes_np[i], boxes_np[j], iou_threshold):
                union(i, j)

    # Group indices by root
    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    out_boxes: List[np.ndarray] = []
    out_scores: List[float] = []
    out_masks: List[np.ndarray] = []

    for _root, indices in groups.items():
        sub_boxes = boxes_np[indices]
        sub_scores = scores_np[indices]
        sub_masks = masks_bin[indices]  # (K, H, W)

        merged_box = np.array([
            float(np.min(sub_boxes[:, 0])),
            float(np.min(sub_boxes[:, 1])),
            float(np.max(sub_boxes[:, 2])),
            float(np.max(sub_boxes[:, 3])),
        ], dtype=np.float32)
        merged_score = float(np.max(sub_scores))
        merged_mask = (np.max(sub_masks, axis=0) > 0).astype(np.uint8)

        out_boxes.append(merged_box)
        out_scores.append(merged_score)
        out_masks.append(merged_mask)

    return (
        np.stack(out_boxes, axis=0),
        np.array(out_scores, dtype=np.float32),
        np.stack(out_masks, axis=0),
    )


# -----------------------------
# Utilities: RLE encode masks
# -----------------------------
def rle_encode(mask: np.ndarray) -> Dict[str, Any]:
    """
    COCO-style RLE-ish encoding (counts) but stored as list of ints (JSON-friendly).
    mask: HxW boolean/0-1 array
    We encode in row-major order.
    """
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    flat = mask.flatten(order="C")

    counts: List[int] = []
    prev = 0
    run_len = 0
    for v in flat:
        if v == prev:
            run_len += 1
        else:
            counts.append(run_len)
            run_len = 1
            prev = int(v)
    counts.append(run_len)

    return {"counts": counts, "size": [int(mask.shape[0]), int(mask.shape[1])]}


# -----------------------------
# Optional: overlay visualization
# -----------------------------
def overlay_masks_boxes_scores(
    image: Image.Image,
    masks: np.ndarray,          # [N,H,W] uint8 (0/1 or 0..255)
    boxes: np.ndarray,          # [N,4] xyxy
    scores: np.ndarray,         # [N]
    mask_alpha: float = 0.5,
    box_width: int = 3,
    font_size: int = 16,
) -> Image.Image:
    import matplotlib  # local import to avoid server import cost if unused

    img = image.convert("RGBA")

    if masks.dtype != np.uint8:
        masks_u8 = (masks * 255.0).clip(0, 255).astype(np.uint8)
    else:
        masks_u8 = masks

    n = masks_u8.shape[0] if masks_u8.ndim == 3 else 0
    if n == 0:
        return img

    cmap = matplotlib.colormaps.get_cmap("rainbow").resampled(max(n, 1))
    colors = [tuple(int(c * 255) for c in cmap(i)[:3]) for i in range(n)]

    # Composite masks
    for mask_u8, color in zip(masks_u8, colors):
        mask_img = Image.fromarray(mask_u8, mode="L")
        overlay = Image.new("RGBA", img.size, color + (0,))
        alpha = mask_img.point(lambda v: int((v / 255.0) * 255 * mask_alpha))
        overlay.putalpha(alpha)
        img = Image.alpha_composite(img, overlay)

    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    for i in range(min(n, len(boxes))):
        x1, y1, x2, y2 = boxes[i].tolist()
        x1, y1, x2, y2 = map(lambda v: int(round(v)), [x1, y1, x2, y2])

        color = colors[i]
        draw.rectangle([x1, y1, x2, y2], outline=color + (255,), width=box_width)

        label = f"{i}: {float(scores[i]):.3f}"
        pad = 3
        x_text, y_text = x1, max(0, y1 - 22)

        # background
        bbox = draw.textbbox((x_text, y_text), label, font=font)
        draw.rectangle(
            [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
            fill=(0, 0, 0, 160),
        )
        draw.text((x_text, y_text), label, fill=(255, 255, 255, 255), font=font)

    return img


def pil_to_png_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# -----------------------------
# FastAPI app + model lifecycle
# -----------------------------

processor: Optional[Sam3Processor] = None
model: Optional[Sam3Model] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global processor, model, DEVICE, USE_AMP, DTYPE
    DEVICE = pick_device()
    USE_AMP = DEVICE.type == "cuda"
    DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32

    processor = Sam3Processor.from_pretrained(MODEL_NAME)
    model = Sam3Model.from_pretrained(MODEL_NAME)
    model.to(DEVICE)
    model.eval()
    if DEVICE.type == "cuda":
        model.to(dtype=torch.float16)

    yield

    model = None
    processor = None
    if DEVICE and DEVICE.type == "cuda":
        torch.cuda.empty_cache()

app = FastAPI(title="SAM3 Segmentation Service", version="1.0.0", lifespan=lifespan)


class SegmentResponse(BaseModel):
    width: int
    height: int
    prompt: str
    threshold: float
    mask_threshold: float
    num_objects: int
    boxes_xyxy: List[List[float]]
    scores: List[float]
    masks_rle: List[Dict[str, Any]]
    overlay_png_base64: Optional[str] = None


@app.get("/health")
async def health() -> JSONResponse:
    """Health check for orchestration; reports status and loaded model."""
    device_type = DEVICE.type if DEVICE is not None else "not_loaded"
    return JSONResponse({
        "status": "healthy",
        "service": "sam",
        "device": device_type,
        "model": MODEL_NAME,
    })


@app.post("/segment", response_model=SegmentResponse)
async def segment(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    threshold: float = Form(0.5),
    mask_threshold: float = Form(0.5),
    return_overlay: bool = Form(False),
    iou_suppress: bool = Form(False),
    iou_threshold: float = Form(0.5),
) -> SegmentResponse:
    if processor is None or model is None or DEVICE is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    # Read image
    try:
        raw = await image.read()
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    width, height = pil.size

    # Prepare inputs
    inputs = processor(images=pil, text=prompt, return_tensors="pt")
    # Move tensors to device
    inputs = {k: v.to(DEVICE) if hasattr(v, "to") else v for k, v in inputs.items()}

    # Inference
    with torch.no_grad():
        if USE_AMP:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(**inputs)
        else:
            outputs = model(**inputs)

    # Post-process
    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=float(threshold),
        mask_threshold=float(mask_threshold),
        target_sizes=inputs.get("original_sizes").tolist(),
    )[0]

    # Extract + normalize to CPU numpy
    masks_t = results.get("masks")  # [N,H,W] (likely bool or 0/1)
    boxes_t = results.get("boxes")  # [N,4] xyxy absolute pixels
    scores_t = results.get("scores")  # [N]

    if masks_t is None or len(masks_t) == 0:
        return SegmentResponse(
            width=width,
            height=height,
            prompt=prompt,
            threshold=threshold,
            mask_threshold=mask_threshold,
            num_objects=0,
            boxes_xyxy=[],
            scores=[],
            masks_rle=[],
            overlay_png_base64=None,
        )

    masks_np = masks_t.detach().cpu().numpy()
    # Convert to 0/1 uint8 for encoding (many SAM outputs are bool or float)
    masks_bin = (masks_np > 0).astype(np.uint8)

    boxes_np = boxes_t.detach().cpu().numpy() if boxes_t is not None else np.zeros((len(masks_bin), 4), dtype=np.float32)
    scores_np = scores_t.detach().cpu().numpy() if scores_t is not None else np.zeros((len(masks_bin),), dtype=np.float32)

    if iou_suppress and len(masks_bin) > 0:
        boxes_np, scores_np, masks_bin = _suppress_and_merge_iou(
            boxes_np, scores_np, masks_bin, float(iou_threshold)
        )

    # RLE encode masks
    masks_rle = [rle_encode(m) for m in masks_bin]

    overlay_b64 = None
    if return_overlay:
        # For overlay we want masks as 0..255
        overlay_img = overlay_masks_boxes_scores(
            pil,
            masks_bin * 255,
            boxes_np,
            scores_np,
        )
        overlay_b64 = pil_to_png_base64(overlay_img)

    return SegmentResponse(
        width=width,
        height=height,
        prompt=prompt,
        threshold=threshold,
        mask_threshold=mask_threshold,
        num_objects=int(len(masks_bin)),
        boxes_xyxy=boxes_np.tolist(),
        scores=[float(s) for s in scores_np.tolist()],
        masks_rle=masks_rle,
        overlay_png_base64=overlay_b64,
    )


def _parse_args():
    import argparse
    p = argparse.ArgumentParser(description="SAM3 Segmentation Service")
    p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host")
    p.add_argument("--port", type=int, default=8002, help="Bind port")
    p.add_argument("--model-name", type=str, default="facebook/sam3", help="HuggingFace model name")
    p.add_argument("--device", type=str, default=None, choices=["cuda", "mps", "cpu"], help="Device (default: auto)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    apply_config(model_name=args.model_name, device=args.device)
    uvicorn.run(app, host=args.host, port=args.port)
