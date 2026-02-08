import argparse
import base64
import io
import json
from typing import Any, Dict, List, Tuple

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt


def rle_decode(rle: Dict[str, Any]) -> np.ndarray:
    """
    Decode the JSON-friendly RLE we used in the server:
      rle = {"counts": [..], "size": [H, W]}
    Counts are run-lengths over row-major (C-order) flattened array,
    starting with number of zeros.
    Returns uint8 mask of shape (H, W) with values {0,1}.
    """
    counts: List[int] = rle["counts"]
    h, w = rle["size"]
    total = h * w

    flat = np.zeros(total, dtype=np.uint8)
    idx = 0
    val = 0  # starts with zeros run
    for run_len in counts:
        if run_len > 0 and val == 1:
            flat[idx: idx + run_len] = 1
        idx += run_len
        val ^= 1  # toggle 0<->1
        if idx > total:
            raise ValueError("RLE decode overflow; counts exceed mask size")

    if idx != total:
        raise ValueError(f"RLE decode mismatch; got {idx}, expected {total}")

    return flat.reshape((h, w), order="C")


def overlay_masks_boxes_scores(
    image: Image.Image,
    masks: np.ndarray,        # [N,H,W] uint8 0/1 or 0..255
    boxes: np.ndarray,        # [N,4] xyxy
    scores: np.ndarray,       # [N]
    mask_alpha: float = 0.5,
    box_width: int = 3,
    font_size: int = 16,
) -> Image.Image:
    import matplotlib  # local import

    img = image.convert("RGBA")

    if masks.dtype != np.uint8:
        masks_u8 = (masks * 255.0).clip(0, 255).astype(np.uint8)
    else:
        masks_u8 = masks

    # ensure 0..255 for alpha composition
    if masks_u8.max() <= 1:
        masks_u8 = (masks_u8 * 255).astype(np.uint8)

    n = masks_u8.shape[0] if masks_u8.ndim == 3 else 0
    if n == 0:
        return img

    cmap = matplotlib.colormaps.get_cmap("rainbow").resampled(max(n, 1))
    colors = [tuple(int(c * 255) for c in cmap(i)[:3]) for i in range(n)]

    # composite masks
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

        label = f"{i}: {float(scores[i]):.3f}" if i < len(scores) else f"{i}"
        pad = 3
        tx, ty = x1, max(0, y1 - 22)

        bbox = draw.textbbox((tx, ty), label, font=font)
        draw.rectangle(
            [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
            fill=(0, 0, 0, 160),
        )
        draw.text((tx, ty), label, fill=(255, 255, 255, 255), font=font)

    return img


def decode_overlay_png_b64(b64_str: str) -> Image.Image:
    data = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(data)).convert("RGBA")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000/segment", help="Segmentation endpoint URL")
    parser.add_argument("--image", required=True, help="Path to local image file")
    parser.add_argument("--prompt", required=True, help="Text prompt, e.g. 'lesion'")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    args = parser.parse_args()

    # Load original image locally (for local overlay reconstruction)
    original = Image.open(args.image).convert("RGB")

    # Call API
    with open(args.image, "rb") as f:
        files = {"image": (args.image, f, "application/octet-stream")}
        data = {
            "prompt": args.prompt,
            "threshold": str(args.threshold),
            "mask_threshold": str(args.mask_threshold),
            "return_overlay": "true",
        }
        resp = requests.post(args.url, files=files, data=data, timeout=300)

    if resp.status_code != 200:
        print("Request failed:", resp.status_code)
        print(resp.text)
        raise SystemExit(1)

    out = resp.json()

    # Print core output
    print("\n=== API Response (summary) ===")
    print("prompt:", out.get("prompt"))
    print("image size:", out.get("width"), "x", out.get("height"))
    print("num_objects:", out.get("num_objects"))
    if out.get("scores"):
        print("scores:", [round(s, 4) for s in out["scores"]])
    if out.get("boxes_xyxy"):
        print("boxes_xyxy[0:3]:", out["boxes_xyxy"][:3])

    # Print full JSON if you want (comment out if too large)
    # print(json.dumps(out, indent=2)[:5000], "...\n")
    if out.get("num_objects") > 0:
        # 1) Show overlay returned by API
        overlay_b64 = out.get("overlay_png_base64")
        if not overlay_b64:
            raise RuntimeError("API did not return overlay_png_base64 (did you set return_overlay=true?)")

        api_overlay = decode_overlay_png_b64(overlay_b64)

        # 2) Reconstruct overlay locally from masks/boxes/scores + original image
        masks_rle = out.get("masks_rle", [])
        boxes = np.array(out.get("boxes_xyxy", []), dtype=np.float32)
        scores = np.array(out.get("scores", []), dtype=np.float32)

        masks = []
        for rle in masks_rle:
            m = rle_decode(rle)  # (H,W) uint8 0/1
            masks.append(m)
        masks = np.stack(masks, axis=0) if len(masks) else np.zeros((0, original.height, original.width), dtype=np.uint8)

        local_overlay = overlay_masks_boxes_scores(
            original,
            masks,
            boxes,
            scores,
            mask_alpha=0.5,
            box_width=3,
        )

        # Display both overlays
        plt.figure()
        plt.title("Overlay returned by API (decoded base64 PNG)")
        plt.imshow(api_overlay)
        plt.axis("off")

        plt.figure()
        plt.title("Overlay reconstructed locally from masks/boxes/scores")
        plt.imshow(local_overlay)
        plt.axis("off")

        plt.show()


if __name__ == "__main__":
    main()