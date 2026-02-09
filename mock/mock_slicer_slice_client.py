"""
Mock 3D Slicer DICOMweb client for the slice analysis service (per-axis center indices).

Sends a DICOM series to the slice analysis endpoint with axial/sagittal/coronal slice
indices as query parameters. Use for local or integration testing without 3D Slicer.

When the service returns SAM segmentation results (overlay_png_base64), use --show-sam
to display a slider of overlayed images (for when SAM is added to slice_analysis_service).

Usage:
    python -m nairAI.mock.mock_slicer_slice_client /path/to/dicom_series --axial-slice 20 --sagittal-slice 30 --coronal-slice 25 [--url URL] [--show-sam]
    python nairAI/mock/mock_slicer_slice_client.py ./my_study --axial-slice 20 --sagittal-slice 30 --coronal-slice 25 --url http://127.0.0.1:8000/dicom-web/studies --show-sam
"""

import argparse
import base64
import copy
import io
import uuid
import time

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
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


def collect_dicoms(dicom_dir: str | Path) -> list[Path]:
    """Return sorted list of files in directory (all treated as DICOM)."""
    path = Path(dicom_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Not a directory: {dicom_dir}")
    files = [p for p in path.iterdir() if p.is_file()]
    return sorted(files)


def _strip_overlay_in_seg(seg: dict | None) -> None:
    """In-place: set overlay_png_base64 to '<omitted>' in a single sam_segmentation dict."""
    if isinstance(seg, dict) and "overlay_png_base64" in seg:
        seg["overlay_png_base64"] = "<omitted>"


def _strip_overlay_in_finding(finding: dict) -> None:
    """In-place: set overlay_png_base64 to '<omitted>' in sam_segmentation, window, and sam_segmentations."""
    for seg in [finding.get("sam_segmentation")] + [
        w.get("sam_segmentation") for w in finding.get("sam_segmentation_window", [])
    ]:
        _strip_overlay_in_seg(seg)
    for entry in finding.get("sam_segmentations", []):
        if isinstance(entry, dict):
            _strip_overlay_in_seg(entry.get("sam_segmentation"))


def _data_for_print(data: dict) -> dict:
    """Return a copy of data with overlay_png_base64 omitted (too long for console)."""
    out = copy.deepcopy(data)
    # analysis_service shape
    for finding in out.get("llm_response", {}).get("findings", []):
        _strip_overlay_in_finding(finding)
    # slice_analysis_service shape (per_view + all_findings)
    for finding in out.get("all_findings", []):
        _strip_overlay_in_finding(finding)
    for view_name in ("axial", "sagittal", "coronal"):
        view_data = out.get("per_view", {}).get(view_name, {})
        for finding in view_data.get("findings", []):
            _strip_overlay_in_finding(finding)
        for r in view_data.get("sam_slice_results", []):
            if isinstance(r, dict):
                _strip_overlay_in_seg(r.get("sam_segmentation"))
    return out


def _decode_overlay_png_b64(b64_str: str) -> Image.Image:
    """Decode base64 PNG overlay from SAM/analysis response."""
    data = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(data)).convert("RGBA")


def _overlays_from_findings(findings: list, prefix: str) -> list[tuple[str, Image.Image]]:
    """Extract (label, overlay_image) from a list of findings (analysis or slice_analysis)."""
    overlays: list[tuple[str, Image.Image]] = []
    for i, finding in enumerate(findings):
        seg = finding.get("sam_segmentation")
        if seg and seg.get("overlay_png_base64"):
            img = _decode_overlay_png_b64(seg["overlay_png_base64"])
            vsi = finding.get("localization", {}).get("volume_slice_index", finding.get("slice_indices_visible", "?"))
            overlays.append((f"{prefix} finding {i} / center (vsi={vsi})", img))
        for w in finding.get("sam_segmentation_window", []):
            seg = w.get("sam_segmentation")
            if not seg or not seg.get("overlay_png_base64"):
                continue
            img = _decode_overlay_png_b64(seg["overlay_png_base64"])
            off = w.get("offset_from_center", "?")
            vsi = w.get("volume_slice_index", "?")
            overlays.append((f"{prefix} finding {i} / offset {off} (vsi={vsi})", img))
        # slice_analysis_service: finding.sam_segmentations = [{ slice_index, sam_segmentation }, ...]
        for seg_entry in finding.get("sam_segmentations", []):
            if not isinstance(seg_entry, dict):
                continue
            seg = seg_entry.get("sam_segmentation")
            if not seg or not seg.get("overlay_png_base64"):
                continue
            img = _decode_overlay_png_b64(seg["overlay_png_base64"])
            si = seg_entry.get("slice_index", "?")
            overlays.append((f"{prefix} finding {i} / slice {si}", img))
    return overlays


def _overlays_from_sam_slice_results(sam_slice_results: list, view_name: str) -> list[tuple[str, Image.Image]]:
    """Extract (label, overlay_image) from per_view.*.sam_slice_results (slice_analysis_service)."""
    overlays: list[tuple[str, Image.Image]] = []
    for r in sam_slice_results or []:
        seg = r.get("sam_segmentation") if isinstance(r, dict) else None
        if not seg or not seg.get("overlay_png_base64"):
            continue
        img = _decode_overlay_png_b64(seg["overlay_png_base64"])
        si = r.get("slice_index", "?")
        overlays.append((f"{view_name} slice {si}", img))
    return overlays


def extract_sam_overlays(data: dict) -> list[tuple[str, Image.Image]]:
    """
    Extract (label, overlay_image) from slice_analysis or analysis service response.
    Handles llm_response.findings (analysis_service), per_view findings + sam_slice_results (slice_analysis).
    """
    overlays: list[tuple[str, Image.Image]] = []
    # analysis_service shape
    findings = data.get("llm_response", {}).get("findings", [])
    overlays.extend(_overlays_from_findings(findings, "Analysis"))
    # slice_analysis_service: per-view findings and per-view sam_slice_results
    for view_name in ("axial", "sagittal", "coronal"):
        view_data = data.get("per_view", {}).get(view_name, {})
        findings = view_data.get("findings", [])
        overlays.extend(_overlays_from_findings(findings, view_name.capitalize()))
        overlays.extend(_overlays_from_sam_slice_results(
            view_data.get("sam_slice_results", []),
            view_name.capitalize(),
        ))
    return overlays


def show_sam_slider(overlays: list[tuple[str, Image.Image]]) -> None:
    """Display overlayed images in a matplotlib window with a slice slider."""
    if not overlays:
        return

    fig, ax = plt.subplots()
    plt.subplots_adjust(bottom=0.15)
    ax.set_title("SAM segmentation overlays (from analysis response)")
    ax.axis("off")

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
        description="Send a DICOM series to slice analysis STOW-RS endpoint with per-axis slice indices (mock 3D Slicer client)."
    )
    parser.add_argument(
        "dicom_dir",
        help="Path to directory containing DICOM files of one series",
    )
    parser.add_argument(
        "--axial-slice",
        type=int,
        required=True,
        help="Center slice index for the axial plane (Superior–Inferior)",
    )
    parser.add_argument(
        "--sagittal-slice",
        type=int,
        required=True,
        help="Center slice index for the sagittal plane (Left–Right)",
    )
    parser.add_argument(
        "--coronal-slice",
        type=int,
        required=True,
        help="Center slice index for the coronal plane (Anterior–Posterior)",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/dicom-web/studies",
        help="Slice analysis STOW-RS endpoint URL (default: http://127.0.0.1:8000/dicom-web/studies)",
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
        help="Show slider of SAM overlay images from the response (if any; for when SAM is added to slice_analysis_service)",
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
    params = {
        "axial_slice": args.axial_slice,
        "sagittal_slice": args.sagittal_slice,
        "coronal_slice": args.coronal_slice,
    }

    start_time = time.time()
    response = requests.post(
        args.url,
        data=body,
        headers=headers,
        params=params,
        timeout=args.timeout,
    )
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
            print("No SAM overlays in response (no findings or SAM not yet added to service).", flush=True)


if __name__ == "__main__":
    main()
