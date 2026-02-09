"""
3D Slicer-style DICOMweb STOW-RS client for sending a DICOM series to the analysis service.

Reads DICOM files from a directory, builds a multipart/related body, and POSTs
to the DICOMweb studies endpoint (e.g. analysis_service). Use for local or
integration testing without 3D Slicer.

When the analysis service returns SAM segmentation results (overlay_png_base64),
use --show-sam to display a slider of overlayed images from all findings and
their slice windows.

Usage:
    python -m nairAI.mock.mock_slicer_client /path/to/dicom_series [--url URL] [--show-sam]
    python nairAI/mock/mock_slicer_client.py ./my_study --url http://127.0.0.1:8000/dicom-web/studies --show-sam
"""

import argparse
import base64
import io
import uuid
import time

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import copy
from matplotlib.widgets import Slider
import numpy as np
import requests
from PIL import Image


def build_multipart(dicom_paths: list[Path]) -> tuple[str, bytes]:
    """Build multipart/related body and boundary for DICOM STOW-RS."""
    boundary = f"dicom-{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for path in dicom_paths:
        data = path.read_bytes()
        parts.append(f"--{boundary}\r\n".encode("utf-8"))
        parts.append(b"Content-Type: application/dicom\r\n")
        parts.append(f"Content-Length: {len(data)}\r\n\r\n".encode("utf-8"))
        parts.append(data)
        parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return boundary, b"".join(parts)


def _data_for_print(data: dict) -> dict:
    """Return a copy of data with overlay_png_base64 omitted (too long for console)."""
    out = copy.deepcopy(data)
    for finding in out.get("llm_response", {}).get("findings", []):
        for seg in [finding.get("sam_segmentation")] + [
            w.get("sam_segmentation") for w in finding.get("sam_segmentation_window", [])
        ]:
            if isinstance(seg, dict) and "overlay_png_base64" in seg:
                seg["overlay_png_base64"] = "<omitted>"
    return out


def collect_dicoms(dicom_dir: str | Path) -> list[Path]:
    """Return sorted list of files in directory (all treated as DICOM)."""
    path = Path(dicom_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Not a directory: {dicom_dir}")
    files = [p for p in path.iterdir() if p.is_file()]
    return sorted(files)


def _decode_overlay_png_b64(b64_str: str) -> Image.Image:
    """Decode base64 PNG overlay from SAM/analysis response (same as mock_sam_client)."""
    data = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(data)).convert("RGBA")


def extract_sam_overlays(data: dict) -> list[tuple[str, Image.Image]]:
    """
    Extract (label, overlay_image) from analysis service response.
    Collects overlays from finding.sam_segmentation (center) and
    finding.sam_segmentation_window (slices before/after).
    """
    overlays: list[tuple[str, Image.Image]] = []
    findings = data.get("llm_response", {}).get("findings", [])

    for i, finding in enumerate(findings):
        loc = finding.get("localization", {})
        vsi_center = loc.get("axial_slice_index", "?")

        # Center slice overlay
        seg = finding.get("sam_segmentation")
        if seg and seg.get("overlay_png_base64"):
            img = _decode_overlay_png_b64(seg["overlay_png_base64"])
            overlays.append((f"Finding {i} / center (vsi={vsi_center})", img))

        # Window slices (3 before, 3 after)
        for w in finding.get("sam_segmentation_window", []):
            seg = w.get("sam_segmentation")
            if not seg or not seg.get("overlay_png_base64"):
                continue
            img = _decode_overlay_png_b64(seg["overlay_png_base64"])
            off = w.get("offset_from_center", "?")
            vsi = w.get("axial_slice_index", "?")
            overlays.append((f"Finding {i} / offset {off} (vsi={vsi})", img))

    return overlays


def show_sam_slider(overlays: list[tuple[str, Image.Image]]) -> None:
    """Display overlayed images in a matplotlib window with a slice slider."""
    if not overlays:
        return

    fig, ax = plt.subplots()
    plt.subplots_adjust(bottom=0.15)
    ax.set_title("SAM segmentation overlays (from analysis response)")
    ax.axis("off")

    # First image (use array so set_data works in update)
    label, img0 = overlays[0]
    arr0 = ax.imshow(np.asarray(img0))
    ax.set_title(label, fontsize=10)

    slider_ax = fig.add_axes([0.2, 0.04, 0.6, 0.04])
    slider = Slider(
        slider_ax,
        "Slice",
        0,
        len(overlays) - 1,
        valinit=0,
        valstep=1,
    )

    def update(_: Any) -> None:
        idx = int(slider.val)
        label, img = overlays[idx]
        arr0.set_data(np.asarray(img))
        ax.set_title(label, fontsize=10)
        fig.canvas.draw_idle()

    slider.on_changed(update)
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send a DICOM series to a DICOMweb STOW-RS endpoint (mock 3D Slicer client)."
    )
    parser.add_argument(
        "dicom_dir",
        help="Path to directory containing DICOM files of one series",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/dicom-web/studies",
        help="DICOMweb STOW-RS endpoint URL (default: http://127.0.0.1:8000/dicom-web/studies)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1200,
        help="Request timeout in seconds (default: 1200)",
    )
    parser.add_argument(
        "--show-sam",
        action="store_true",
        help="Show slider of SAM overlay images from the analysis response (if any)",
    )
    args = parser.parse_args()

    dicom_paths = collect_dicoms(args.dicom_dir)
    if not dicom_paths:
        raise SystemExit("No files found in the provided DICOM directory.")

    boundary, body = build_multipart(dicom_paths)
    headers = {
        "Content-Type": f'multipart/related; type="application/dicom"; boundary="{boundary}"',
        "Accept": "application/json",
    }
    start_time = time.time()
    response = requests.post(args.url, data=body, headers=headers, timeout=args.timeout)
    elapsed = time.time() - start_time
    print(f"Request completed in {elapsed:.2f} seconds")
    response.raise_for_status()
    data = response.json()
    print(_data_for_print(data))

    if args.show_sam:
        overlays = extract_sam_overlays(data)
        if overlays:
            show_sam_slider(overlays)
        else:
            print("No SAM overlays in response (no findings or SAM not run).", flush=True)


if __name__ == "__main__":
    main()
