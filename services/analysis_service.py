import os
import re
import io
import json
import base64
import time
from pathlib import Path
from typing import List, Tuple, Optional, Any

import numpy as np
import nibabel as nib
import dicom2nifti
import requests
from PIL import Image
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from openai import OpenAI

# -----------------------------------------------------------------------------
# CONFIG (set via apply_config() from CLI args before starting server)
# -----------------------------------------------------------------------------
ROTATE_K: int = 0
DICOM_INPUT_DIR: str = "/tmp/dicom_in"
NIFTI_CONVERT_DIR: str = "/tmp/nifti_out"
NIFTI_OUTPUT_DIR: str = ""
DISPLAY_SLICES: bool = False
LLM_URL: str = "http://127.0.0.1:8080/v1"
LLM_API_KEY: str = "not-needed"
LLM_MODEL: str = "google/medgemma-1.5-4b-it"
NUM_SLICES: int = 40
TARGET_SIZE: int = 224
AXIS_TO_SAMPLE: int = 1
REORIENT_TO: str = "LAS"
REVERSE_INDICES: bool = False
FLIP_LEFT_RIGHT: bool = False
SAM_URL: str = "http://127.0.0.1:8002"
SAM_DEBUG: bool = False  # print SAM response and show overlay on slice


def apply_config(
    *,
    rotate_k: int = 0,
    dicom_input_dir: str = "/tmp/dicom_in",
    nifti_convert_dir: str = "/tmp/nifti_out",
    nifti_output_dir: str = "",
    display_slices: bool = False,
    llm_url: str = "http://127.0.0.1:8080",
    llm_api_key: str = "not-needed",
    llm_model: str = "google/medgemma-1.5-4b-it",
    num_slices: int = 40,
    target_size: int = 224,
    axis_to_sample: int = 1,
    reorient_to: str = "LAS",
    reverse_indices: bool = False,
    flip_left_right: bool = False,
    sam_url: str = "http://127.0.0.1:8081",
    sam_debug: bool = False,
) -> None:
    global ROTATE_K, DICOM_INPUT_DIR, NIFTI_CONVERT_DIR, NIFTI_OUTPUT_DIR
    global DISPLAY_SLICES, LLM_URL, LLM_API_KEY, LLM_MODEL
    global NUM_SLICES, TARGET_SIZE, AXIS_TO_SAMPLE, REORIENT_TO, REVERSE_INDICES, FLIP_LEFT_RIGHT
    global SAM_URL, SAM_DEBUG
    ROTATE_K = rotate_k
    DICOM_INPUT_DIR = dicom_input_dir
    NIFTI_CONVERT_DIR = nifti_convert_dir
    NIFTI_OUTPUT_DIR = nifti_output_dir
    DISPLAY_SLICES = display_slices
    LLM_URL = llm_url.rstrip("/")
    LLM_API_KEY = llm_api_key
    LLM_MODEL = llm_model
    NUM_SLICES = num_slices
    TARGET_SIZE = target_size
    AXIS_TO_SAMPLE = axis_to_sample
    REORIENT_TO = reorient_to.upper()
    REVERSE_INDICES = reverse_indices
    FLIP_LEFT_RIGHT = flip_left_right
    SAM_URL = (sam_url or "").rstrip("/")
    SAM_DEBUG = sam_debug

INSTRUCTION = """ 
### Role
You are a Neuroradiology Assistant. Your task is to analyze 40 axial MRI slices to detect and localize major brain lesions.

### Input
- 40 Axial MRI Slices ([Slice 1] to [Slice 40])
- Orientation: Left is left, nose is up

### Task
1. Scan all slices to detect major lesions (tumors, masses, infarcts, hemorrhages, or significant abnormalities).
2. Localize each lesion to a brain lobe: frontal, temporal, parietal, or occipital.
3. If no major lesion is found, report "Normal Study" with empty findings.

### Rules
- ONLY report major lesions. Ignore minor incidental findings and normal variants.
- Be concise: max 2 sentences of reasoning.
- No filler phrases (e.g., "Certainly," "Based on the images").
- Normal Study = findings must be an empty array [].

### Output Format
[Brief Reasoning]

```json
{
  "diagnosis": string | "Normal Study",
  "findings": [
    {
      "description": string,
      "localization": {
        "primary_slice_index": integer,
        "lobe": "frontal" | "temporal" | "parietal" | "occipital",
        "hemisphere": "left" | "right" | "bilateral"
      },
      "confidence_score": float (0.0-1.0)
    }
  ]
}
```
"""

APP = FastAPI(title="Analysis Service", description="DICOMweb STOW-RS + NIfTI + LLM analysis", version="0.1.0")


# -----------------------------------------------------------------------------
# HEALTH (self + downstream LLM)
# -----------------------------------------------------------------------------
@APP.get("/health")
async def health() -> JSONResponse:
    """Self status and downstream LLM health (GET {LLM_URL}/health)."""
    payload: dict[str, Any] = {"status": "healthy", "service": "analysis"}
    llm_health_url = f"{LLM_URL}/health"
    try:
        r = requests.get(llm_health_url, timeout=2)
        payload["llm"] = {"status": "healthy" if r.ok else "unhealthy", "url": llm_health_url}
    except Exception as e:
        payload["llm"] = {"status": "unhealthy", "url": llm_health_url, "error": str(e)}
    return JSONResponse(payload)


# -----------------------------------------------------------------------------
# DEBUG / HASH UTILS
# -----------------------------------------------------------------------------

def _display_slices(slices: List[np.ndarray]) -> None:
    if not slices:
        return

    fig, ax = plt.subplots()
    plt.subplots_adjust(bottom=0.2)
    ax.set_title("Preprocessed Axial Slices")
    # Compute vmin, vmax for the middle slice for initial display
    initial_slice = slices[0]
    image = ax.imshow(initial_slice, cmap="gray", vmin=initial_slice.min(), vmax=initial_slice.max())
    ax.axis("off")

    slider_ax = fig.add_axes([0.2, 0.08, 0.6, 0.04])
    slider = Slider(slider_ax, "Slice", 0, len(slices) - 1, valinit=0, valstep=1)

    def update(_):
        idx = int(slider.val)
        slc = slices[idx]
        image.set_data(slc)
        image.set_clim(slc.min(), slc.max())
        fig.canvas.draw_idle()

    slider.on_changed(update)
    plt.show()


def _display_reorient_volume_slider(volume: np.ndarray, axis: int = 2) -> None:
    """Display 3D volume in a slider window using the given axis as the slice index (after reorient, before swap/flip/rotate)."""
    dim_size = volume.shape[axis]
    if dim_size == 0:
        return
    indices: List[Any] = [slice(None)] * 3
    indices[axis] = 0
    slice_0 = np.asarray(volume[tuple(indices)], dtype=np.float32).squeeze()
    slice_0_norm = _norm(slice_0)

    fig, ax = plt.subplots()
    plt.subplots_adjust(bottom=0.2)
    ax.set_title("Reoriented volume (axis 2 = slice)")
    image = ax.imshow(slice_0_norm, cmap="gray", vmin=0, vmax=255)
    ax.axis("off")

    slider_ax = fig.add_axes([0.2, 0.08, 0.6, 0.04])
    slider = Slider(slider_ax, "Slice (axis 2)", 0, dim_size - 1, valinit=0, valstep=1)

    def update(_: Any) -> None:
        idx = int(slider.val)
        indices[axis] = idx
        slc = np.asarray(volume[tuple(indices)], dtype=np.float32).squeeze()
        slc_norm = _norm(slc)
        image.set_data(slc_norm)
        image.set_clim(0, 255)
        ax.set_title(f"Reoriented volume — slice {idx} (axis {axis})")
        fig.canvas.draw_idle()

    slider.on_changed(update)
    plt.show()


# -----------------------------------------------------------------------------
# MULTIPART PARSING
# -----------------------------------------------------------------------------
def _extract_boundary(content_type: str) -> bytes:
    match = re.search(r'boundary="?([^";]+)"?', content_type, re.IGNORECASE)
    if not match:
        raise ValueError("Missing multipart boundary")
    return match.group(1).encode("utf-8")

def _split_multipart(body: bytes, boundary: bytes) -> List[bytes]:
    delimiter = b"--" + boundary
    segments = body.split(delimiter)
    payloads = []
    for segment in segments:
        segment = segment.strip()
        if not segment or segment == b"--":
            continue
        if segment.endswith(b"--"):
            segment = segment[:-2].strip()
        if b"\r\n\r\n" in segment:
            _, payload = segment.split(b"\r\n\r\n", 1)
        elif b"\n\n" in segment:
            _, payload = segment.split(b"\n\n", 1)
        else:
            continue
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        payloads.append(payload)
    return payloads

# -----------------------------------------------------------------------------
# DICOM -> NIFTI
# -----------------------------------------------------------------------------
def _convert_payloads_to_nifti(payloads: List[bytes]) -> nib.Nifti1Image:
    dicom_dir = Path(DICOM_INPUT_DIR)
    out_dir = Path(NIFTI_CONVERT_DIR)
    dicom_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # clean
    for existing in dicom_dir.glob("*.dcm"):
        existing.unlink(missing_ok=True)
    for existing in out_dir.glob("*.nii*"):
        existing.unlink(missing_ok=True)

    # write slices as .dcm
    for idx, payload in enumerate(payloads):
        path = dicom_dir / f"slice_{idx:06d}.dcm"
        path.write_bytes(payload)

    # NOTE: reorient=False here; we optionally reorient ourselves after load.
    dicom2nifti.convert_directory(
        str(dicom_dir),
        str(out_dir),
        compression=True,
        reorient=False,
    )

    nifti_files = sorted(out_dir.glob("*.nii*"))
    if not nifti_files:
        raise RuntimeError("dicom2nifti did not produce a NIfTI file")
    return nib.load(str(nifti_files[0]))

def _reorient_volume(nifti_img: nib.Nifti1Image, target: str) -> Tuple[nib.Nifti1Image, np.ndarray]:
    """
    Reorient to a canonical axis code ordering.
    - target="LAS" means axcodes ("L","A","S")
    - target="RAS" means ("R","A","S")
    - target="NONE" skips
    """
    if target == "NONE":
        data = nifti_img.get_fdata(dtype=np.float32)
        return nifti_img, data

    if target not in ("LAS", "RAS"):
        raise ValueError(f"Unsupported REORIENT_TO={target}. Use LAS/RAS/NONE.")

    desired = ("L", "A", "S") if target == "LAS" else ("R", "A", "S")

    affine = nifti_img.affine
    data = nifti_img.get_fdata(dtype=np.float32)

    current_ornt = nib.orientations.io_orientation(affine)
    target_ornt = nib.orientations.axcodes2ornt(desired)
    transform = nib.orientations.ornt_transform(current_ornt, target_ornt)

    data2 = nib.orientations.apply_orientation(data, transform)
    new_affine = affine @ nib.orientations.inv_ornt_aff(transform, data2.shape)
    return nib.Nifti1Image(data2, new_affine), data2

def _rotate_volume(volume: np.ndarray) -> np.ndarray:
    if ROTATE_K % 4 == 0:
        return volume
    # rotate in-plane axes (1,2), keep slice axis (0) intact
    return np.rot90(volume, k=ROTATE_K, axes=(1, 2))

# -----------------------------------------------------------------------------
# Preprocessing: sampling + per-slice norm + resize + rotate(-90)
# -----------------------------------------------------------------------------
def _sample_indices_floor(dim_size: int, num_slices: int) -> np.ndarray:
    if dim_size <= 0:
        return np.array([], dtype=int)
    num_slices = max(1, min(num_slices, dim_size))
    return np.linspace(0, dim_size - 1, num_slices).astype(int)

def _norm(slice_2d: np.ndarray) -> np.ndarray:
    """
    Slice-wise min/max scaling.
    """
    s = slice_2d.astype(np.float32)
    mn = float(np.min(s))
    mx = float(np.max(s))
    if mx <= mn:
        out = np.zeros_like(s, dtype=np.uint8)
        return out
    s = (s - mn) / (mx - mn) * 255.0
    s = np.clip(s, 0, 255).astype(np.uint8)
    return s

def _encode_slice(img: Image.Image) -> str:
    format = "jpeg"
    with io.BytesIO() as img_bytes:
        img.save(img_bytes, format=format)
        img_bytes.seek(0)
        encoded_string = base64.b64encode(img_bytes.getbuffer()).decode("utf-8")
    return f"data:image/{format};base64,{encoded_string}"

def _get_sampled_slices(
    volume: np.ndarray,
    axis: int,
    num_slices: int,
    target_size: Tuple[int, int]
) -> Tuple[List[Image.Image], List[np.ndarray]]:
    """
    - indices via linspace + astype(int)
    - np.take + moveaxis to bring sampled axis to front
    - per-slice norm()
    - PIL resize bilinear
    - rotate(-90)
    """
    dim_size = volume.shape[axis]
    indices = _sample_indices_floor(dim_size, num_slices)
    if REVERSE_INDICES:
        indices = indices[::-1]

    raw_slices = np.take(volume, indices, axis=axis)
    raw_slices = np.moveaxis(raw_slices, axis, 0)


    processed_imgs: List[Image.Image] = []
    processed_arrays: List[np.ndarray] = []

    for i, s in enumerate(raw_slices):
        norm_slice = _norm(s)  # uint8

        img = Image.fromarray(norm_slice).resize(target_size, resample=Image.BILINEAR)
        img = img.rotate(-90)
        if FLIP_LEFT_RIGHT:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        arr = np.array(img, dtype=np.uint8)
        processed_imgs.append(img)
        processed_arrays.append(arr)

    return processed_imgs, processed_arrays


def _get_volume_slice_as_pil(
    volume: np.ndarray,
    slice_index: int,
    axis: int,
    target_size: Tuple[int, int],
) -> Image.Image:
    """Extract one slice from the full volume and apply same preprocessing as _get_sampled_slices (norm, resize, rotate -90, optional flip)."""
    dim_size = volume.shape[axis]
    if slice_index < 0 or slice_index >= dim_size:
        raise ValueError(f"slice_index {slice_index} out of range [0, {dim_size})")
    indices: List[Any] = [slice(None)] * 3
    indices[axis] = slice_index
    slice_2d = np.asarray(volume[tuple(indices)], dtype=np.float32).squeeze()
    norm_slice = _norm(slice_2d)
    img = Image.fromarray(norm_slice).resize(target_size, resample=Image.BILINEAR)
    return img


# -----------------------------------------------------------------------------
# LLM
# -----------------------------------------------------------------------------

def _build_llm_messages(encoded_slices: List[str]) -> List[dict]:
    content = [{"type": "input_text", "text": INSTRUCTION}]
    for idx, slice_b64 in enumerate(encoded_slices, 1):
        content.append({"type": "input_image", "image_url": slice_b64})
        content.append({"type": "input_text", "text": f"Slice {idx}"})

    return [{"role": "user", "content": content}]


def _build_identification_messages(encoded_slices: List[str], analysis: str) -> List[dict]:
    identification_instruction = """
    ### Role
You are a highly specialized Neuroradiology Assistant powered by MedGemma 1.5. Your task is to analyze a volume of 40 axial MRI slices to identify pathologies, anatomical landmarks, or surgical targets for neuronavigation.

### Input Specifications
- Data: 40 Axial Slices (Sequence: [Slice 1] to [Slice 40]).
- Modality: MRI (Axial orientation).
- Context: Each image is pre-processed with specific orientation (left is left and tip of the nose is up)
- Target: """ + analysis.strip() + """\n

### Execution Rules
1. OBSERVATION: Scan all 40 slices sequentially. Identify the slice indices (1-40) where significant findings appear.
2. STRUCTURE: You MUST output your final assessment in a valid JSON block immediately following the reasoning.
3. CONSTRAINTS: 
   - Total output must not exceed 1000 tokens.
   - Do NOT include conversational filler (e.g., "Certainly," "Based on the images").

### Output Format
```json
{
    "primary_slice_index": integer,
    "confidence_score": float (0.0-1.0)
}
```
    """
    content = [{"type": "input_text", "text": identification_instruction.strip()}]
    for idx, slice_b64 in enumerate(encoded_slices, 1):
        content.append({"type": "input_image", "image_url": slice_b64})
        content.append({"type": "input_text", "text": f"Slice {idx}"})
    return [{"role": "user", "content": content}]


def _call_llm(messages: List[dict]) -> str:
    # Send request to custom server using OpenAI client
    client = OpenAI(
        base_url=LLM_URL,
        api_key=LLM_API_KEY,  # Use a dummy key if server does not require auth
    )
    t0 = time.perf_counter()
    response = client.responses.create(
        model=LLM_MODEL,
        input=messages,
        temperature=0.0
    )
    elapsed = time.perf_counter() - t0
    print(f"[LLM] {elapsed:.2f}s", flush=True)
    return response.output[0].content[0].text


def _call_sam(
    slice_image: Image.Image,
    prompt: str = "lesion",
    iou_suppress: bool = True,
    iou_threshold: float = 0.5,
) -> Optional[dict]:
    """POST slice image to SAM service /segment; returns JSON response or None on failure.
    When iou_suppress is True, SAM merges overlapping detections (box union, mask OR, max score)."""
    if not SAM_URL:
        return None
    url = f"{SAM_URL}/segment"
    buf = io.BytesIO()
    slice_image.save(buf, format="PNG")
    buf.seek(0)
    try:
        t0 = time.perf_counter()
        r = requests.post(
            url,
            files={"image": ("slice.png", buf.getvalue(), "image/png")},
            data={
                "prompt": prompt,
                "return_overlay": "true",
                "threshold": "0.5",
                "mask_threshold": "0.5",
                "iou_suppress": "true" if iou_suppress else "false",
                "iou_threshold": str(iou_threshold),
            },
            timeout=60,
        )
        r.raise_for_status()
        elapsed = time.perf_counter() - t0
        print(f"[SAM] {elapsed:.2f}s", flush=True)
        return r.json()
    except Exception as e:
        print(f"[SAM] request failed: {e}", flush=True)
        return None


def parse_llm_text_to_json(text):
    # Try to extract findings array from a JSON code block (```json ... ```)
    findings = []
    analysis = None

    # 1. Attempt to extract a JSON code block
    match = re.search(r"```json\s*([\s\S]*?)\s*```", text)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                findings = parsed.get("findings", [])
                if analysis is None and "diagnosis" in parsed:
                    analysis = parsed.get("diagnosis") or ""
            else:
                findings = parsed if isinstance(parsed, list) else []
        except Exception:
            findings = []
    else:
        # If no JSON found, try to find empty findings array [] after "Findings"
        findings_match = re.search(r"\[Findings\][\s\S]*?(\[\s*\])", text, re.IGNORECASE)
        if findings_match:
            findings = []
        else:
            findings = []

    # 2. Extract analysis string (the "reasoning" or "diagnosis")
    # Prefer brief reasoning block if present
    analysis = None
    brief_rsn = re.search(r"\[Brief Reasoning\]\s*([\s\S]*?)(?=(\[Findings\]|\[Diagnosis\]|```|$))", text, re.IGNORECASE)
    if brief_rsn:
        analysis = brief_rsn.group(1).strip()
    else:
        # If "Normal Study" present in input, use that explicitly
        if re.search(r'Normal Study', text, re.IGNORECASE):
            analysis = "Normal Study"
        else:
            # Try to extract a diagnosis after 'Diagnosis:' or 'diagnosis'
            diag_match = re.search(r"(Diagnosis|diagnosis)[\s:]*([^\n]+)", text, re.IGNORECASE)
            if diag_match:
                analysis = diag_match.group(2).strip()
            else:
                # Fallback: Take first single non-empty line before code/Findings/Diagnosis section
                pre_json = text.split("```")[0]
                for line in pre_json.splitlines():
                    l = line.strip()
                    if l and not re.match(r'\[?(Diagnosis|Findings|Brief Reasoning)\]?', l, re.IGNORECASE):
                        analysis = l
                        break
        # Edge fallback: analysis still None, and findings is an empty list, means Normal Study
        if analysis is None and findings == []:
            analysis = "Normal Study"

    # Compose output per schema
    return {
        "analysis": analysis if analysis else "",
        "findings": findings if findings is not None else [],
    }

# -----------------------------------------------------------------------------
# ENDPOINT
# -----------------------------------------------------------------------------
@APP.post("/dicom-web/studies")
async def stow_rs(request: Request) -> JSONResponse:
    content_type = request.headers.get("content-type", "")
    if "multipart/related" not in content_type.lower():
        raise HTTPException(status_code=415, detail="Expected multipart/related content type")

    try:
        boundary = _extract_boundary(content_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    body = await request.body()
    payloads = _split_multipart(body, boundary)
    if not payloads:
        raise HTTPException(status_code=400, detail="No DICOM payloads found")

    # Convert to NIfTI
    try:
        nifti_img = _convert_payloads_to_nifti(payloads)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"NIfTI conversion failed: {exc}") from exc

    # Load volume
    nifti_img2, volume = _reorient_volume(nifti_img, REORIENT_TO)
    if DISPLAY_SLICES:
        _display_reorient_volume_slider(volume, axis=2)
    # Keep reoriented-only volume for SAM (before swap/flip/rotate); index mapping below
    reorient_volume = np.asarray(volume).copy()

    # --- Re-orient layout to match Code #1 (bitwise)
    volume = np.swapaxes(volume, 1, 2)
    volume = volume[:, ::-1, ::-1]

    if NIFTI_OUTPUT_DIR:
        os.makedirs(NIFTI_OUTPUT_DIR, exist_ok=True)
        out_path = os.path.join(NIFTI_OUTPUT_DIR, "received_series.nii.gz")
        nib.save(nifti_img2, out_path)

    # Optional extra volume rotation (OFF by default)
    volume2 = _rotate_volume(volume)

    # Sample + per-slice normalize + resize + rotate(-90)
    normalized_imgs, normalized_slices = _get_sampled_slices(
        volume=volume2,
        axis=AXIS_TO_SAMPLE,
        num_slices=NUM_SLICES,
        target_size=(TARGET_SIZE, TARGET_SIZE),
    )

    # SAM : Map display slice index (1..NUM_SLICES) -> volume slice index (0-based) in volume2
    dim_size = volume2.shape[AXIS_TO_SAMPLE]
    sample_indices = _sample_indices_floor(dim_size, NUM_SLICES)
    REORIENT_SLICE_AXIS = 2
    reorient_slice_dim = reorient_volume.shape[REORIENT_SLICE_AXIS]
    if REVERSE_INDICES:
        sample_indices = sample_indices[::-1]
    # Reoriented-volume index for SAM: volume2 is (swapaxes + flip + rotate) of reorient_volume.
    # We sample along axis AXIS_TO_SAMPLE (1) of volume2, which is the dimension that was axis 2
    # of reorient_volume (after swapaxes(1,2), original axis 2 became axis 1). So the same slice
    # in reorient_volume is at axis 2, index = volume_slice_index (no reverse formula needed).

    encoded_slices = []
    for img in normalized_imgs:
        encoded_slices.append(_encode_slice(img))

    if DISPLAY_SLICES:
        _display_slices(normalized_slices)

    messages = _build_llm_messages(encoded_slices)
    llm_text = _call_llm(messages)
    llm_result = parse_llm_text_to_json(llm_text)

    if llm_result.get("findings"):
        for finding in llm_result["findings"]:
            messages_id = _build_identification_messages(encoded_slices, finding["description"])
            identification_text = _call_llm(messages_id)
            match = re.search(r"```json\s*(\{.*?\})\s*```", identification_text, re.DOTALL)
            if match:
                identification_json = json.loads(match.group(1))
            else:
                raise ValueError("No JSON block found in LLM identification_text")
            primary_slice_index = identification_json["primary_slice_index"]
            finding.setdefault("localization", {})["primary_slice_index"] = primary_slice_index
            finding["confidence_score"] = identification_json["confidence_score"]

            # Map slice number (1-based) to volume/DICOM index (0-based)
            zero_based = primary_slice_index - 1
            volume_slice_index: Optional[int] = None
            if 0 <= zero_based < len(sample_indices):
                volume_slice_index = int(sample_indices[zero_based])
                finding["localization"]["axial_slice_index"] = reorient_slice_dim - (volume_slice_index + 1)

            # SAM segmentation: center slice + window of before and after from full volume
            finding["sam_segmentation"] = None
            finding["sam_segmentation_window"] = []

            if volume_slice_index is not None and SAM_URL:
                def get_slice_img(idx):
                    return _get_volume_slice_as_pil(
                        reorient_volume,
                        reorient_slice_dim - (idx + 1),
                        REORIENT_SLICE_AXIS,
                        (TARGET_SIZE, TARGET_SIZE),
                    )

                center_idx = volume_slice_index
                visited_indices = set()
                slice_results = []

                # Center slice
                try:
                    slice_img = get_slice_img(center_idx)
                except ValueError:
                    slice_img = None
                if slice_img is not None:
                    sam_resp = _call_sam(slice_img, prompt="lesion")
                    slice_results.append((center_idx, 0, sam_resp))
                    visited_indices.add(center_idx)

                # Forward until no objects
                forward_idx = center_idx + 1
                while forward_idx < reorient_slice_dim:
                    try:
                        slice_img = get_slice_img(forward_idx)
                    except ValueError:
                        break
                    sam_resp = _call_sam(slice_img, prompt="lesion")
                    n_obj = sam_resp.get("num_objects") if sam_resp else 0
                    if not sam_resp or n_obj == 0:
                        break
                    slice_results.append((forward_idx, forward_idx - center_idx, sam_resp))
                    visited_indices.add(forward_idx)
                    forward_idx += 1

                # Backward until no objects
                backward_idx = center_idx - 1
                while backward_idx >= 0:
                    try:
                        slice_img = get_slice_img(backward_idx)
                    except ValueError:
                        break
                    sam_resp = _call_sam(slice_img, prompt="lesion")
                    n_obj = sam_resp.get("num_objects") if sam_resp else 0
                    if not sam_resp or n_obj == 0:
                        break
                    slice_results.append((backward_idx, backward_idx - center_idx, sam_resp))
                    visited_indices.add(backward_idx)
                    backward_idx -= 1

                # Sort slice_results by offset from center
                slice_results.sort(key=lambda x: x[1])

                kept_list = []
                for (slc_idx, offset, sam_resp) in slice_results:
                    kept_list.append({
                        "axial_slice_index": reorient_slice_dim - (slc_idx + 1),
                        "offset_from_center": offset,
                        "sam_segmentation": sam_resp,
                    })
                    if offset == 0 and finding["sam_segmentation"] is None:
                        finding["sam_segmentation"] = sam_resp

                finding["sam_segmentation_window"] = kept_list

    return JSONResponse(
        {
            "status": "ok",
            "received_instances": len(payloads),
            "slices_sent": len(encoded_slices),
            "llm_response": llm_result,
        }
    )


def _parse_args() -> Any:
    import argparse
    p = argparse.ArgumentParser(description="Analysis service: DICOMweb STOW-RS + NIfTI + LLM")
    p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host")
    p.add_argument("--port", type=int, default=8000, help="Bind port")
    p.add_argument("--rotate-k", type=int, default=0, help="Extra rot90 on volume")
    p.add_argument("--dicom-input-dir", type=str, default="/tmp/dicom_in", help="DICOM temp input dir")
    p.add_argument("--nifti-convert-dir", type=str, default="/tmp/nifti_out", help="NIfTI convert output dir")
    p.add_argument("--nifti-output-dir", type=str, default="", help="If set, save received_series.nii.gz")
    p.add_argument("--display-slices", action="store_true", help="Show slice viewer")
    p.add_argument("--llm-url", type=str, default="http://127.0.0.1:8080", help="LLM/VLM API base URL")
    p.add_argument("--llm-api-key", type=str, default="not-needed", help="LLM API key")
    p.add_argument("--llm-model", type=str, default="google/medgemma-1.5-4b-it", help="LLM model name")
    p.add_argument("--num-slices", type=int, default=40, help="Number of slices to sample")
    p.add_argument("--target-size", type=int, default=224, help="Slice resize (width, height)")
    p.add_argument("--axis-to-sample", type=int, default=1, help="Axis for slice sampling")
    p.add_argument("--reorient-to", type=str, default="LAS", choices=["LAS", "RAS", "NONE"], help="Reorient volume")
    p.add_argument("--reverse-indices", action="store_true", help="Reverse slice indices")
    p.add_argument("--flip-left-right", action="store_true", help="Flip slices left-right")
    p.add_argument("--sam-url", type=str, default="http://127.0.0.1:8081", help="SAM segmentation service URL")
    p.add_argument("--sam-debug", action="store_true", help="Print SAM response and show overlay on slice (debug)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    apply_config(
        rotate_k=args.rotate_k,
        dicom_input_dir=args.dicom_input_dir,
        nifti_convert_dir=args.nifti_convert_dir,
        nifti_output_dir=args.nifti_output_dir,
        display_slices=args.display_slices,
        llm_url=args.llm_url,
        llm_api_key=args.llm_api_key,
        llm_model=args.llm_model,
        num_slices=args.num_slices,
        target_size=args.target_size,
        axis_to_sample=args.axis_to_sample,
        reorient_to=args.reorient_to,
        reverse_indices=args.reverse_indices,
        flip_left_right=args.flip_left_right,
        sam_url=args.sam_url,
        sam_debug=args.sam_debug,
    )
    uvicorn.run(APP, host=args.host, port=args.port)
