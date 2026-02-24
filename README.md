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

## Requirements

- Python 3.10+
- See `nairAI/requirements.txt` for the launcher (PyYAML, requests). Individual services have additional dependencies (FastAPI, uvicorn, OpenAI client, nibabel, dicom2nifti, Pillow; MedGemma VLM uses MLX and related packages — use the project’s environment).
