import os
import re
import io
import json
import base64
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import nibabel as nib
import dicom2nifti
import requests
from PIL import Image
from fastapi import FastAPI, Request, HTTPException, Query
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
LLM_URL: str = "http://127.0.0.1:8080"
LLM_API_KEY: str = "not-needed"
LLM_MODEL: str = "google/medgemma-1.5-4b-it"
TARGET_SIZE: int = 224
REORIENT_TO: str = "LAS"
FLIP_LEFT_RIGHT: bool = False
# Number of extra slices on each side of center per view. Total per view = 2 * WINDOW + 1
WINDOW: int = 1
SAM_URL: str = "http://127.0.0.1:8081"
SAM_DEBUG: bool = False

# Axis mapping after reorientation + swapaxes:
#   axis 0 → Sagittal, axis 1 → Axial, axis 2 → Coronal
AXIS_AXIAL = 1
AXIS_SAGITTAL = 0
AXIS_CORONAL = 2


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
    target_size: int = 224,
    reorient_to: str = "LAS",
    flip_left_right: bool = False,
    window: int = 1,
    sam_url: str = "http://127.0.0.1:8081",
    sam_debug: bool = False,
) -> None:
    global ROTATE_K, DICOM_INPUT_DIR, NIFTI_CONVERT_DIR, NIFTI_OUTPUT_DIR
    global DISPLAY_SLICES, LLM_URL, LLM_API_KEY, LLM_MODEL
    global TARGET_SIZE, REORIENT_TO, FLIP_LEFT_RIGHT, WINDOW
    global SAM_URL, SAM_DEBUG
    ROTATE_K = rotate_k
    DICOM_INPUT_DIR = dicom_input_dir
    NIFTI_CONVERT_DIR = nifti_convert_dir
    NIFTI_OUTPUT_DIR = nifti_output_dir
    DISPLAY_SLICES = display_slices
    LLM_URL = (llm_url or "").rstrip("/")
    LLM_API_KEY = llm_api_key
    LLM_MODEL = llm_model
    TARGET_SIZE = target_size
    REORIENT_TO = reorient_to.upper()
    FLIP_LEFT_RIGHT = flip_left_right
    WINDOW = window
    SAM_URL = (sam_url or "").rstrip("/")
    SAM_DEBUG = sam_debug

# -----------------------------------------------------------------------------
# Per-view prompt template.
# {view_name} will be replaced with "Axial", "Sagittal", or "Coronal".
# {num_slices} will be replaced with the number of slices provided.
# {slice_indices} will be replaced with the list of slice indices.
# -----------------------------------------------------------------------------
VIEW_INSTRUCTION = """
### Role
You are a senior Neuroradiology AI Assistant. You will analyze a set of MRI brain slices from the **{view_name}** plane to detect and localize significant brain pathology.

### Image Orientation & Labelling
You are being shown **{num_slices} consecutive {view_name} slices** (indices: {slice_indices}).

{view_orientation}

### Analysis Protocol — Follow These Steps IN ORDER

**Step 1 — Examine Each Slice**
For EACH of the {num_slices} slices, answer:
  a) What major anatomical structures are visible? (e.g., lateral ventricles, thalamus,
     cerebellum, brainstem, cortex, midline falx, corpus callosum)
  b) Is there any abnormal signal intensity, mass, midline shift, edema, hemorrhage,
     or other pathology VISIBLE IN THIS SPECIFIC IMAGE?
  c) If YES: describe the abnormality's location within the image (which quadrant/region),
     approximate size, and signal characteristics (hyperintense, hypointense, mixed).
  d) If NO: state "No significant abnormality seen on this slice."

**Step 2 — Cross-Reference Across Slices**
  - If an abnormality is found on ONE slice, check whether it is ALSO independently
    visible on adjacent slices.
  - A large lesion may span multiple consecutive slices. A smaller lesion may appear
    on only 1 or 2 slices.
  - CRITICAL: Do NOT assume a finding is visible on a slice just because you found it
    on another slice. You MUST actually see the abnormality in that specific image.

**Step 3 — Hemisphere Verification**
  - Determine the hemisphere of each finding (left, right, bilateral, midline).
{hemisphere_guidance}

**Step 4 — Summary**
  Summarize all significant findings visible in the {view_name} slices.
  If no significant pathology → "No significant findings on {view_name} view."

### Rules
- ONLY report significant pathology: tumors, masses, infarcts, hemorrhages, large
  cysts, major white matter disease, or other clinically important abnormalities.
- IGNORE minor incidental findings, normal variants, and age-appropriate changes.
- You MUST write your step-by-step reasoning (Steps 1-4) BEFORE the JSON block.
- Do NOT use filler phrases ("Certainly,", "Based on the images,", "I'd be happy to").

### JSON Output Format
After your reasoning, output EXACTLY one JSON block:

```json
{{
  "view": "{view_name_lower}",
  "diagnosis": "<diagnosis for this view>" or "Normal Study",
  "findings": [
    {{
      "description": "<what the abnormality is>",
      "localization": {{
        "lobe": "frontal" | "temporal" | "parietal" | "occipital" | "cerebellum" | "brainstem" | "other",
        "hemisphere": "left" | "right" | "bilateral" | "midline"
      }},
      "slice_indices_visible": [<list of slice indices where the finding is visible>],
      "confidence": <float 0.0-1.0>
    }}
  ]
}}
```

Field definitions:
  - "view": always "{view_name_lower}".
  - "slice_indices_visible": array of integer slice indices where the finding is visible.
  - "findings" MUST be [] (empty array) for Normal Study.
"""

# Per-view orientation text
AXIAL_ORIENTATION = """  AXIAL SLICE orientation (horizontal cross-section viewed from below):
    - Patient's LEFT hemisphere → LEFT side of the image.
    - Patient's RIGHT hemisphere → RIGHT side of the image.
    - Anterior (nose/front) → TOP of image.
    - Posterior (occiput/back) → BOTTOM of image."""

SAGITTAL_ORIENTATION = """  SAGITTAL SLICE orientation (vertical cross-section viewed from the left side):
    - Anterior (nose/front) → LEFT side of image.
    - Posterior (occiput/back) → RIGHT side of image.
    - Superior (top of head) → TOP of image.
    - NOTE: A midline sagittal slice does NOT lateralize left vs right.
      If the cut is off-midline, determine which hemisphere it passes through."""

CORONAL_ORIENTATION = """  CORONAL SLICE orientation (vertical cross-section viewed from the front):
    - Patient's LEFT hemisphere → LEFT side of the image.
    - Patient's RIGHT hemisphere → RIGHT side of the image.
    - Superior (top of head) → TOP of image."""

# Per-view hemisphere guidance
AXIAL_HEMISPHERE = """  - Patient's LEFT = image LEFT. Is the lesion on the left or right
    side of the image? That directly tells you the hemisphere."""

SAGITTAL_HEMISPHERE = """  - A midline sagittal cut does not lateralize. If the cut is off-midline,
    note which hemisphere the slice traverses based on the slice index."""

CORONAL_HEMISPHERE = """  - Patient's LEFT = image LEFT. Is the lesion on the left or right
    side of the image? That directly tells you the hemisphere."""

VIEW_CONFIG = {
    "axial": {
        "orientation": AXIAL_ORIENTATION,
        "hemisphere": AXIAL_HEMISPHERE,
    },
    "sagittal": {
        "orientation": SAGITTAL_ORIENTATION,
        "hemisphere": SAGITTAL_HEMISPHERE,
    },
    "coronal": {
        "orientation": CORONAL_ORIENTATION,
        "hemisphere": CORONAL_HEMISPHERE,
    },
}


APP = FastAPI(
    title="Slice Analysis Service",
    description="DICOMweb STOW-RS + multi-view (axial/sagittal/coronal) LLM analysis",
    version="0.1.0",
)


# -----------------------------------------------------------------------------
# HEALTH (self + downstream LLM)
# -----------------------------------------------------------------------------
@APP.get("/health")
async def health() -> JSONResponse:
    """Self status and downstream LLM + SAM health."""
    payload: Dict[str, Any] = {"status": "healthy", "service": "slice_analysis"}
    llm_health_url = f"{LLM_URL}/health"
    try:
        r = requests.get(llm_health_url, timeout=2)
        payload["llm"] = {"status": "healthy" if r.ok else "unhealthy", "url": llm_health_url}
    except Exception as e:
        payload["llm"] = {"status": "unhealthy", "url": llm_health_url, "error": str(e)}
    if SAM_URL:
        sam_health_url = f"{SAM_URL}/health"
        try:
            r = requests.get(sam_health_url, timeout=2)
            payload["sam"] = {"status": "healthy" if r.ok else "unhealthy", "url": sam_health_url}
        except Exception as e:
            payload["sam"] = {"status": "unhealthy", "url": sam_health_url, "error": str(e)}
    return JSONResponse(payload)


# -----------------------------------------------------------------------------
# DEBUG / DISPLAY UTILS
# -----------------------------------------------------------------------------

def _display_slices_with_slider(view_slices: Dict[str, List[Tuple[int, np.ndarray]]]) -> None:
    """Display the 3 views with a slider to navigate through the window of slices.

    Parameters
    ----------
    view_slices : dict
        Mapping of view name -> list of (slice_index, numpy_array) tuples.
    """
    view_names = list(view_slices.keys())
    num_views = len(view_names)

    fig, axes = plt.subplots(1, num_views, figsize=(6 * num_views, 6))
    if num_views == 1:
        axes = [axes]
    plt.subplots_adjust(bottom=0.25)

    # State: current index into each view's slice list
    current_idx = {name: len(slices) // 2 for name, slices in view_slices.items()}

    # Initial display
    img_objs = {}
    for ax, name in zip(axes, view_names):
        idx = current_idx[name]
        slice_idx, arr = view_slices[name][idx]
        im = ax.imshow(arr, cmap="gray")
        ax.set_title(f"{name.capitalize()} — slice {slice_idx}")
        ax.axis("off")
        img_objs[name] = im

    # Create one slider per view
    sliders = {}
    for i, name in enumerate(view_names):
        num_slices = len(view_slices[name])
        ax_slider = plt.axes([0.15 + i * (0.7 / num_views), 0.08, 0.6 / num_views, 0.04])
        slider = Slider(
            ax_slider, f"{name.capitalize()}",
            0, num_slices - 1,
            valinit=current_idx[name],
            valstep=1,
        )
        sliders[name] = slider

    def make_update(view_name):
        def update(val):
            idx = int(val)
            slice_idx, arr = view_slices[view_name][idx]
            img_objs[view_name].set_data(arr)
            # Update title
            for ax, n in zip(axes, view_names):
                if n == view_name:
                    ax.set_title(f"{view_name.capitalize()} — slice {slice_idx}")
            fig.canvas.draw_idle()
        return update

    for name in view_names:
        sliders[name].on_changed(make_update(name))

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
# Preprocessing: single slice extraction + norm + resize + rotate(-90)
# -----------------------------------------------------------------------------
def _norm(slice_2d: np.ndarray) -> np.ndarray:
    """Slice-wise min/max scaling."""
    s = slice_2d.astype(np.float32)
    mn = float(np.min(s))
    mx = float(np.max(s))
    if mx <= mn:
        return np.zeros_like(s, dtype=np.uint8)
    s = (s - mn) / (mx - mn) * 255.0
    s = np.clip(s, 0, 255).astype(np.uint8)
    return s

def _encode_slice(img: Image.Image) -> str:
    fmt = "jpeg"
    with io.BytesIO() as img_bytes:
        img.save(img_bytes, format=fmt)
        img_bytes.seek(0)
        encoded_string = base64.b64encode(img_bytes.getbuffer()).decode("utf-8")
    return f"data:image/{fmt};base64,{encoded_string}"

def _extract_single_slice(
    volume: np.ndarray,
    axis: int,
    slice_index: int,
    target_size: Tuple[int, int],
    rotation_deg: int = -90,
    flip_lr: bool = False,
) -> Tuple[Image.Image, np.ndarray]:
    """
    Extract one slice from the volume along the given axis at slice_index.
    Applies: norm -> resize -> rotate(rotation_deg) -> optional flip_lr.
    Returns (PIL Image, numpy array).
    """
    dim_size = volume.shape[axis]
    if slice_index < 0 or slice_index >= dim_size:
        raise ValueError(
            f"slice_index={slice_index} is out of range for axis={axis} "
            f"with dim_size={dim_size}"
        )

    raw_slice = np.take(volume, slice_index, axis=axis)
    norm_slice = _norm(raw_slice)

    img = Image.fromarray(norm_slice).resize(target_size, resample=Image.BILINEAR)
    img = img.rotate(rotation_deg)
    if flip_lr or FLIP_LEFT_RIGHT:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    arr = np.array(img, dtype=np.uint8)
    return img, arr


# -----------------------------------------------------------------------------
# WINDOW-BASED SLICE EXTRACTION
# -----------------------------------------------------------------------------

def _extract_window_slices(
    volume: np.ndarray,
    axis: int,
    center_slice: int,
    window: int,
    target_size: Tuple[int, int],
    rotation_deg: int = -90,
    flip_lr: bool = False,
) -> List[Tuple[int, Image.Image, np.ndarray]]:
    """
    Extract a window of slices centered on center_slice.
    Returns list of (slice_index, PIL Image, numpy array) for each valid slice
    in the range [center_slice - window, center_slice + window].
    Slices that fall outside volume bounds are clamped.
    """
    dim_size = volume.shape[axis]
    start = max(0, center_slice - window)
    end = min(dim_size - 1, center_slice + window)

    results = []
    for si in range(start, end + 1):
        img, arr = _extract_single_slice(
            volume, axis, si, target_size,
            rotation_deg=rotation_deg, flip_lr=flip_lr,
        )
        results.append((si, img, arr))
    return results


# -----------------------------------------------------------------------------
# LLM
# -----------------------------------------------------------------------------

def _build_view_prompt(view_name: str, slice_indices: List[int]) -> str:
    """Build the instruction prompt for a single view, filling in the template."""
    config = VIEW_CONFIG[view_name.lower()]
    return VIEW_INSTRUCTION.format(
        view_name=view_name.capitalize(),
        view_name_lower=view_name.lower(),
        num_slices=len(slice_indices),
        slice_indices=", ".join(str(s) for s in slice_indices),
        view_orientation=config["orientation"],
        hemisphere_guidance=config["hemisphere"],
    )


def _build_single_view_messages(
    view_name: str,
    slices: List[Tuple[int, str]],
) -> List[dict]:
    """
    Build LLM messages for a single view pass.

    Parameters
    ----------
    view_name : str
        "axial", "sagittal", or "coronal"
    slices : list of (slice_index, base64_encoded_image)
    """
    slice_indices = [s[0] for s in slices]
    prompt_text = _build_view_prompt(view_name, slice_indices)

    content = [{"type": "input_text", "text": prompt_text}]
    for slice_idx, b64 in slices:
        content.append({"type": "input_image", "image_url": b64})
        content.append({"type": "input_text", "text": f"{view_name.capitalize()} Slice #{slice_idx}"})

    return [{"role": "user", "content": content}]


def _call_llm(messages: List[dict]) -> str:
    client = OpenAI(
        base_url=LLM_URL,
        api_key=LLM_API_KEY,
    )
    t0 = time.perf_counter()
    response = client.responses.create(
        model=LLM_MODEL,
        input=messages,
        temperature=0.0,
        max_output_tokens=4096,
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


# -----------------------------------------------------------------------------
# PARSING & VALIDATION
# -----------------------------------------------------------------------------

VALID_SLICES = {"axial", "sagittal", "coronal"}
VALID_LOBES = {"frontal", "temporal", "parietal", "occipital", "cerebellum", "brainstem", "other"}
VALID_HEMISPHERES = {"left", "right", "bilateral", "midline"}


def _normalize_visible_on(value) -> List[str]:
    """Normalize visible_on to a list of valid slice names."""
    if isinstance(value, list):
        result = [v.strip().lower() for v in value if isinstance(v, str)]
    elif isinstance(value, str):
        result = [v.strip().lower() for v in value.split(",") if v.strip()]
    else:
        result = []
    result = [v for v in result if v in VALID_SLICES]
    return result if result else []


def _validate_finding(finding: dict, view_name: str) -> Optional[dict]:
    """Validate and normalize a single finding dict from a per-view LLM response."""
    if not isinstance(finding, dict):
        return None

    description = finding.get("description", "")
    if not isinstance(description, str) or not description.strip():
        description = "Unspecified finding"

    # --- localization ---
    loc = finding.get("localization", {})
    if not isinstance(loc, dict):
        loc = {}
    lobe = loc.get("lobe", "other")
    if not isinstance(lobe, str) or lobe.strip().lower() not in VALID_LOBES:
        lobe = "other"
    else:
        lobe = lobe.strip().lower()

    hemisphere = loc.get("hemisphere", "bilateral")
    if not isinstance(hemisphere, str) or hemisphere.strip().lower() not in VALID_HEMISPHERES:
        hemisphere = "bilateral"
    else:
        hemisphere = hemisphere.strip().lower()

    # --- slice_indices_visible ---
    slice_indices_visible = finding.get("slice_indices_visible", [])
    if not isinstance(slice_indices_visible, list):
        slice_indices_visible = []
    slice_indices_visible = [s for s in slice_indices_visible if isinstance(s, int)]

    # --- confidence ---
    confidence = finding.get("confidence", finding.get("confidence_score", 0.0))
    try:
        confidence = float(confidence)
        confidence = max(0.0, min(1.0, confidence))
    except (TypeError, ValueError):
        confidence = 0.0

    return {
        "description": description.strip(),
        "localization": {
            "lobe": lobe,
            "hemisphere": hemisphere,
        },
        "view": view_name.lower(),
        "slice_indices_visible": slice_indices_visible,
        "confidence": round(confidence, 2),
    }


def _extract_reasoning(text: str) -> str:
    """Extract the step-by-step reasoning that appears before the JSON block."""
    parts = re.split(r"```(?:json)?", text, maxsplit=1)
    reasoning = parts[0].strip() if parts else ""
    reasoning = re.sub(r"^#+\s*(Analysis|Output|Result|JSON)\s*$", "", reasoning,
                       flags=re.MULTILINE | re.IGNORECASE).strip()
    return reasoning


def parse_single_view_response(text: str, view_name: str) -> dict:
    """Parse the LLM output for a single view into a structured dict.

    Returns:
      {
        "view": str,
        "raw_llm_output": str,
        "reasoning": str,
        "diagnosis": str,
        "findings": [validated finding dicts]
      }
    """
    raw_text = text.strip() if text else ""
    findings = []
    diagnosis = None

    reasoning = _extract_reasoning(raw_text)

    # 1. Attempt to extract JSON code block
    json_match = re.search(r"```json\s*([\s\S]*?)\s*```", raw_text)
    if json_match:
        try:
            parsed = json.loads(json_match.group(1))
            if isinstance(parsed, dict):
                diagnosis = parsed.get("diagnosis", None)
                raw_findings = parsed.get("findings", [])
                if isinstance(raw_findings, list):
                    for f in raw_findings:
                        validated = _validate_finding(f, view_name)
                        if validated is not None:
                            findings.append(validated)
        except json.JSONDecodeError:
            findings = []

    # 2. Fallback: try raw JSON
    if diagnosis is None and not findings:
        raw_json_match = re.search(
            r'\{\s*"(?:view|diagnosis)"\s*:\s*[\s\S]*?"findings"\s*:\s*\[[\s\S]*?\]\s*\}',
            raw_text,
        )
        if raw_json_match:
            try:
                parsed = json.loads(raw_json_match.group(0))
                if isinstance(parsed, dict):
                    diagnosis = parsed.get("diagnosis", None)
                    raw_findings = parsed.get("findings", [])
                    if isinstance(raw_findings, list):
                        for f in raw_findings:
                            validated = _validate_finding(f, view_name)
                            if validated is not None:
                                findings.append(validated)
            except json.JSONDecodeError:
                pass

    # 3. Fallback diagnosis from free text
    if diagnosis is None:
        if re.search(r"Normal Study", raw_text, re.IGNORECASE):
            diagnosis = "Normal Study"
        else:
            step4_match = re.search(
                r"Step\s*4[^:]*[:—\-]\s*(.*?)(?:\n|$)", raw_text, re.IGNORECASE
            )
            if step4_match:
                diagnosis = step4_match.group(1).strip().rstrip(".")
            else:
                diag_match = re.search(
                    r"(?:diagnosis|final diagnosis)[\s:—\-]+([^\n]+)",
                    raw_text,
                    re.IGNORECASE,
                )
                if diag_match:
                    diagnosis = diag_match.group(1).strip()

    if diagnosis is None:
        diagnosis = "Normal Study" if not findings else "See findings"

    if diagnosis.strip().lower() == "normal study":
        findings = []

    return {
        "view": view_name.lower(),
        "raw_llm_output": raw_text,
        "reasoning": reasoning,
        "diagnosis": diagnosis,
        "findings": findings,
    }


def _merge_view_results(
    axial_result: dict,
    sagittal_result: dict,
    coronal_result: dict,
) -> dict:
    """Merge the 3 per-view LLM results into a single unified JSON response."""
    all_findings = []
    all_findings.extend(axial_result.get("findings", []))
    all_findings.extend(sagittal_result.get("findings", []))
    all_findings.extend(coronal_result.get("findings", []))

    # Build an overall diagnosis
    view_diagnoses = {
        "axial": axial_result.get("diagnosis", "Normal Study"),
        "sagittal": sagittal_result.get("diagnosis", "Normal Study"),
        "coronal": coronal_result.get("diagnosis", "Normal Study"),
    }

    non_normal = [
        d for d in view_diagnoses.values()
        if d.strip().lower() != "normal study"
    ]

    if non_normal:
        overall_diagnosis = "; ".join(non_normal)
    else:
        overall_diagnosis = "Normal Study"

    return {
        "overall_diagnosis": overall_diagnosis,
        "all_findings": all_findings,
        "per_view": {
            "axial": {
                "diagnosis": axial_result["diagnosis"],
                "findings": axial_result["findings"],
                "reasoning": axial_result["reasoning"],
                "raw_llm_output": axial_result["raw_llm_output"],
            },
            "sagittal": {
                "diagnosis": sagittal_result["diagnosis"],
                "findings": sagittal_result["findings"],
                "reasoning": sagittal_result["reasoning"],
                "raw_llm_output": sagittal_result["raw_llm_output"],
            },
            "coronal": {
                "diagnosis": coronal_result["diagnosis"],
                "findings": coronal_result["findings"],
                "reasoning": coronal_result["reasoning"],
                "raw_llm_output": coronal_result["raw_llm_output"],
            },
        },
    }


# -----------------------------------------------------------------------------
# ENDPOINT
# -----------------------------------------------------------------------------
@APP.post("/dicom-web/studies")
async def stow_rs(
    request: Request,
    axial_slice: int = Query(..., description="Center slice index for the axial plane"),
    sagittal_slice: int = Query(..., description="Center slice index for the sagittal plane"),
    coronal_slice: int = Query(..., description="Center slice index for the coronal plane"),
) -> JSONResponse:
    content_type = request.headers.get("content-type", "")
    if "multipart/related" not in content_type.lower():
        raise HTTPException(
            status_code=415, detail="Expected multipart/related content type"
        )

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
        raise HTTPException(
            status_code=400, detail=f"NIfTI conversion failed: {exc}"
        ) from exc

    # Load volume — same reorientation as match_service.py
    nifti_img2, volume = _reorient_volume(nifti_img, REORIENT_TO)
    # Re-orient layout to match original match_service (bitwise identical)
    volume = np.swapaxes(volume, 1, 2)
    volume = volume[:, ::-1, ::-1]

    if NIFTI_OUTPUT_DIR:
        os.makedirs(NIFTI_OUTPUT_DIR, exist_ok=True)
        out_path = os.path.join(NIFTI_OUTPUT_DIR, "received_series.nii.gz")
        nib.save(nifti_img2, out_path)

    # Optional extra volume rotation (OFF by default)
    volume2 = _rotate_volume(volume)

    # Report volume shape so the user can pick valid indices
    vol_shape = volume2.shape
    print(
        f"Volume shape after preprocessing: {vol_shape}  "
        f"(axis 0/sagittal: 0..{vol_shape[0]-1}, "
        f"axis 1/axial: 0..{vol_shape[1]-1}, "
        f"axis 2/coronal: 0..{vol_shape[2]-1})"
    )
    print(f"WINDOW={WINDOW} → {2 * WINDOW + 1} slices per view")

    target_size = (TARGET_SIZE, TARGET_SIZE)

    # -----------------------------------------------------------------
    # Extract window of slices for each view
    # -----------------------------------------------------------------
    try:
        axial_window = _extract_window_slices(
            volume2, AXIS_AXIAL, axial_slice, WINDOW, target_size,
        )
        sagittal_window = _extract_window_slices(
            volume2, AXIS_SAGITTAL, sagittal_slice, WINDOW, target_size,
            rotation_deg=0, flip_lr=True,
        )
        coronal_window = _extract_window_slices(
            volume2, AXIS_CORONAL, coronal_slice, WINDOW, target_size,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -----------------------------------------------------------------
    # Optional display with sliders
    # -----------------------------------------------------------------
    if DISPLAY_SLICES:
        view_slices_for_display = {
            "axial": [(si, arr) for si, _img, arr in axial_window],
            "sagittal": [(si, arr) for si, _img, arr in sagittal_window],
            "coronal": [(si, arr) for si, _img, arr in coronal_window],
        }
        _display_slices_with_slider(view_slices_for_display)

    # -----------------------------------------------------------------
    # Encode slices to base64 for each view
    # -----------------------------------------------------------------
    axial_encoded = [(si, _encode_slice(img)) for si, img, _arr in axial_window]
    sagittal_encoded = [(si, _encode_slice(img)) for si, img, _arr in sagittal_window]
    coronal_encoded = [(si, _encode_slice(img)) for si, img, _arr in coronal_window]

    # -----------------------------------------------------------------
    # 3 LLM passes — one per view
    # -----------------------------------------------------------------
    print("Pass 1/3: Axial view ...")
    axial_messages = _build_single_view_messages("axial", axial_encoded)
    axial_text = _call_llm(axial_messages)
    axial_result = parse_single_view_response(axial_text, "axial")
    print(f"  Axial diagnosis: {axial_result['diagnosis']}")

    print("Pass 2/3: Sagittal view ...")
    sagittal_messages = _build_single_view_messages("sagittal", sagittal_encoded)
    sagittal_text = _call_llm(sagittal_messages)
    sagittal_result = parse_single_view_response(sagittal_text, "sagittal")
    print(f"  Sagittal diagnosis: {sagittal_result['diagnosis']}")

    print("Pass 3/3: Coronal view ...")
    coronal_messages = _build_single_view_messages("coronal", coronal_encoded)
    coronal_text = _call_llm(coronal_messages)
    coronal_result = parse_single_view_response(coronal_text, "coronal")
    print(f"  Coronal diagnosis: {coronal_result['diagnosis']}")

    # -----------------------------------------------------------------
    # Merge all 3 results
    # -----------------------------------------------------------------
    merged = _merge_view_results(axial_result, sagittal_result, coronal_result)

    # -----------------------------------------------------------------
    # SAM segmentation on the slices that were sent to the LLM (per view)
    # -----------------------------------------------------------------
    if merged.get("all_findings"):
        def run_sam_for_view(view_window: List[Tuple[int, Image.Image, np.ndarray]]) -> List[Dict[str, Any]]:
            return [
                {"slice_index": si, "sam_segmentation": _call_sam(img, prompt="lesion")}
                for si, img, _ in view_window
            ]

        axial_sam = run_sam_for_view(axial_window) if SAM_URL else []
        sagittal_sam = run_sam_for_view(sagittal_window) if SAM_URL else []
        coronal_sam = run_sam_for_view(coronal_window) if SAM_URL else []

        # Attach to each finding the SAM results for slices where this finding is visible
        for view_name, view_sam in (
            ("axial", axial_sam),
            ("sagittal", sagittal_sam),
            ("coronal", coronal_sam),
        ):
            for finding in merged["per_view"][view_name].get("findings", []):
                merged["per_view"][view_name]["sam_slice_results"] = view_sam
                indices_visible = finding.get("slice_indices_visible", [])
                finding["sam_segmentations"] = [
                    r for r in view_sam
                    if r["slice_index"] in indices_visible and r.get("sam_segmentation") is not None
                ]

        if SAM_DEBUG and (axial_sam or sagittal_sam or coronal_sam):
            for view_name, view_sam in (("axial", axial_sam), ("sagittal", sagittal_sam), ("coronal", coronal_sam)):
                for r in view_sam:
                    if r.get("sam_segmentation"):
                        s = r["sam_segmentation"]
                        print(f"[SAM] {view_name} slice {r['slice_index']}: num_objects={s.get('num_objects', '?')}", flush=True)

    return JSONResponse(
        {
            "status": "ok",
            "received_instances": len(payloads),
            "volume_shape": list(vol_shape),
            "window": WINDOW,
            "slices_per_view": 2 * WINDOW + 1,
            "center_slices": {
                "axial": axial_slice,
                "sagittal": sagittal_slice,
                "coronal": coronal_slice,
            },
            "actual_slice_ranges": {
                "axial": [s[0] for s in axial_encoded],
                "sagittal": [s[0] for s in sagittal_encoded],
                "coronal": [s[0] for s in coronal_encoded],
            },
            "overall_diagnosis": merged["overall_diagnosis"],
            "all_findings": merged["all_findings"],
            "per_view": merged["per_view"],
        }
    )


def _parse_args() -> Any:
    import argparse
    p = argparse.ArgumentParser(description="Slice analysis service: DICOMweb STOW-RS + axial/sagittal/coronal LLM")
    p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host")
    p.add_argument("--port", type=int, default=8000, help="Bind port")
    p.add_argument("--rotate-k", type=int, default=0, help="Extra rot90 on volume")
    p.add_argument("--dicom-input-dir", type=str, default="/tmp/dicom_in", help="DICOM temp input dir")
    p.add_argument("--nifti-convert-dir", type=str, default="/tmp/nifti_out", help="NIfTI convert output dir")
    p.add_argument("--nifti-output-dir", type=str, default="", help="If set, save received_series.nii.gz")
    p.add_argument("--display-slices", action="store_true", help="Show slice viewer (3 views with sliders)")
    p.add_argument("--llm-url", type=str, default="http://127.0.0.1:8080", help="LLM/VLM API base URL")
    p.add_argument("--llm-api-key", type=str, default="not-needed", help="LLM API key")
    p.add_argument("--llm-model", type=str, default="google/medgemma-1.5-4b-it", help="LLM model name")
    p.add_argument("--target-size", type=int, default=224, help="Slice resize (width, height)")
    p.add_argument("--reorient-to", type=str, default="LAS", choices=["LAS", "RAS", "NONE"], help="Reorient volume")
    p.add_argument("--flip-left-right", action="store_true", help="Flip slices left-right")
    p.add_argument("--window", type=int, default=1, help="Extra slices each side of center per view (2*window+1 per view)")
    p.add_argument("--sam-url", type=str, default="http://127.0.0.1:8002", help="SAM segmentation service URL")
    p.add_argument("--sam-debug", action="store_true", help="Print SAM response summary per slice (debug)")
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
        target_size=args.target_size,
        reorient_to=args.reorient_to,
        flip_left_right=args.flip_left_right,
        window=args.window,
        sam_url=args.sam_url,
        sam_debug=args.sam_debug,
    )
    uvicorn.run(APP, host=args.host, port=args.port)
