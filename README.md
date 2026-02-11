# MedGemma / nairAI

DICOMweb-based analysis pipeline: STOW-RS ingestion, NIfTI conversion, LLM/VLM (MedGemma) analysis, and SAM3 segmentation. Services can be launched from a single config and tested with mock 3D Slicer–style clients.

**Tested and targeting:** Mac Mini M4 Pro with 64 GB RAM.

---

## Quick start

### Launch all services

From the **nairAI** directory, run the launcher with the deployment config. Services start in dependency order and are health-checked before the launcher reports ready.

```bash
cd nairAI
python main.py --config config/medgemma.yaml
```

Or from the repository root:

```bash
python nairAI/main.py --config nairAI/config/medgemma.yaml
```

The config (`config/medgemma.yaml`) defines:

- **MedGemma VLM** (port 8080)
- **SAM3 segmentation service** (port 8081)
- **Analysis service** (port 8000) — DICOMweb STOW-RS + NIfTI + LLM + SAM
- **Slice analysis service** (port 8001) — multi-view (axial/sagittal/coronal) analysis + SAM

Stop with Ctrl+C; the launcher will shut down all child services.

---

## Testing with mock clients

Mock clients send a local DICOM series to the DICOMweb STOW-RS endpoint (no 3D Slicer required). Use your own DICOM directory and the correct base URL (host/port) for the service you are testing.

### Analysis service (single-volume analysis)

Sends a DICOM series to the analysis service. Use the analysis endpoint (default port **8000**). Add `--show-sam` to open a slider of SAM overlay images from the response.

```bash
python nairAI/mock/mock_slicer_client.py --url http://<HOST>:8000/dicom-web/studies --show-sam <PATH_TO_DICOM_SERIES_DIR>
```

Example (local):

```bash
python nairAI/mock/mock_slicer_client.py --url http://127.0.0.1:8000/dicom-web/studies --show-sam ./nairAI/data/essam
```

### Slice analysis service (axial/sagittal/coronal)

Sends a DICOM series to the slice analysis service with center slice indices per plane. Use the slice-analysis endpoint (default port **8001**). Add `--show-sam` to view SAM overlays.

```bash
python nairAI/mock/mock_slicer_slice_client.py --url http://<HOST>:8001/dicom-web/studies --axial-slice <AXIAL> --sagittal-slice <SAGITTAL> --coronal-slice <CORONAL> [--show-sam] <PATH_TO_DICOM_SERIES_DIR>
```

Example (local):

```bash
python nairAI/mock/mock_slicer_slice_client.py --url http://127.0.0.1:8001/dicom-web/studies --axial-slice 45 --sagittal-slice 80 --coronal-slice 120 --show-sam ./nairAI/data/essam
```

Replace `<HOST>` with your server host (e.g. `127.0.0.1` or the machine’s IP if testing remotely). Omit `--url` to use the default `http://127.0.0.1:8000/...` or `http://127.0.0.1:8001/...` depending on the script.

---

## Requirements

- Python 3.10+
- See `nairAI/requirements.txt` for the launcher (PyYAML, requests). Individual services have additional dependencies (FastAPI, uvicorn, OpenAI client, nibabel, dicom2nifti, Pillow; MedGemma VLM uses MLX and related packages — use the project’s environment).
