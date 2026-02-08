# Mock services and clients

Utilities for local and CI testing without full dependencies (e.g. real VLM or 3D Slicer).

## Mock LLM Service (`mock_llm_service.py`)

**Purpose:** Stand-in for the MedGemma/LLM HTTP API. Implements an OpenAI-compatible `/v1/responses` endpoint so the analysis service can run without a real VLM.

**Endpoints:**

- `GET /health` — returns `{"status": "healthy", "service": "mock_llm"}` for orchestration/health checks.
- `POST /v1/responses` — accepts the same payload as the real LLM; returns a fixed "Normal Study" JSON and echoes image count.

**Run:**

```bash
# From repo root (medgemma)
python -m nairAI.mock.mock_llm_service --host 0.0.0.0 --port 8001

# Or directly
python nairAI/mock/mock_llm_service.py --port 8001
```

**Options:** `--host`, `--port` (defaults: `0.0.0.0`, `8001`).

---

## Mock Slicer client (`mock_slicer_client.py`)

**Purpose:** Command-line client that sends a folder of DICOM files to the analysis service via DICOMweb STOW-RS, mimicking what 3D Slicer would do.

**Usage:**

```bash
python -m nairAI.mock.mock_slicer_client /path/to/dicom_series [--url URL] [--timeout SECS] [--show-sam]
python nairAI/mock/mock_slicer_client.py ./my_study --url http://127.0.0.1:8000/dicom-web/studies --show-sam
```

**Options:**

- `dicom_dir` — directory containing one DICOM series (all files are sent).
- `--url` — STOW-RS endpoint (default: `http://127.0.0.1:8000/dicom-web/studies`).
- `--timeout` — request timeout in seconds (default: 1200).
- `--show-sam` — if the analysis response includes SAM segmentation overlays (`overlay_png_base64`), open a slider window to browse all overlayed images (center slice + window slices per finding).

**Requirements:** `requests`, `matplotlib`, `numpy`, `Pillow` (for `--show-sam`). The analysis service (or compatible DICOMweb endpoint) must be running and accept `multipart/related` with DICOM payloads.
