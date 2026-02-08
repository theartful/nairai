"""
3D Slicer-style DICOMweb STOW-RS client for sending a DICOM series to the analysis service.

Reads DICOM files from a directory, builds a multipart/related body, and POSTs
to the DICOMweb studies endpoint (e.g. analysis_service). Use for local or
integration testing without 3D Slicer.

Usage:
    python -m nairAI.mock.mock_slicer_client /path/to/dicom_series [--url URL]
    python nairAI/mock/mock_slicer_client.py ./my_study --url http://127.0.0.1:8000/dicom-web/studies
"""

import argparse
import uuid
from pathlib import Path

import requests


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
    args = parser.parse_args()

    dicom_paths = collect_dicoms(args.dicom_dir)
    if not dicom_paths:
        raise SystemExit("No files found in the provided DICOM directory.")

    boundary, body = build_multipart(dicom_paths)
    headers = {
        "Content-Type": f'multipart/related; type="application/dicom"; boundary="{boundary}"',
        "Accept": "application/json",
    }
    response = requests.post(args.url, data=body, headers=headers, timeout=args.timeout)
    response.raise_for_status()
    print(response.json())


if __name__ == "__main__":
    main()
