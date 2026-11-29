# Presentation runbook

Commands below assume the repository is open in VS Code and the terminal is
PowerShell at the repository root. Start the API and website in two separate
terminals.

## 1. Check the local setup

Use the existing project environment; do not recreate it if `.venv` is already
present:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check backend src tests
Set-Location frontend
npm run build
Set-Location ..
```

In the current environment, PyTorch reports CPU-only and CUDA unavailable.
Use `--cpu` for training commands. Do not copy a CUDA installation command
from an unverified guide into this environment.

## 2. Start the application

Terminal 1, from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

Terminal 2:

```powershell
Set-Location frontend
npm run dev
```

Open <http://localhost:5173> for the dashboard and
<http://127.0.0.1:8000/docs> for Swagger. `/health` confirms service status;
`/model/metadata?dataset=floodnet` checks the FloodNet model metadata.

## 3. Demonstrate a photo sequence

1. Select the matching dataset/inspection type in the dashboard.
2. Enter an area name, if useful.
3. Add a few valid JPEG, PNG, or WebP photos (up to 40).
4. Choose **Analyze** and show the per-photo ranking, class percentages,
   condition estimates, and priority counts.
5. Export the JSON report if a saved example is useful.

The dashboard calls `POST /analyze`. It skips an invalid image and reports its
filename in the response while still analyzing valid photos. If every image is
invalid, the API returns HTTP 400. If the selected model checkpoint is missing,
the API returns HTTP 503 rather than inventing a prediction.

Predicted confidence is not calibrated, and condition/priority values are
transparent heuristics, not engineering safety certification. Facade scene
categories are not interpreted as damage severity.

## 4. Explain the experiment results

Open a third terminal and run:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri .\mlruns --port 5000
```

Then open <http://127.0.0.1:5000>. Compare runs within the same dataset and
check each run's sample count, epochs, image size, architecture, and seed
before comparing metrics. A short run is a pipeline demonstration, not a
claim of production accuracy.

## 5. Re-run the corrected facade baseline

If the facade manifest or local checkpoint is missing, regenerate and train a
small reproducible CPU baseline:

```powershell
.\.venv\Scripts\python.exe -m urban_skin.data.prepare_datasets facade
.\.venv\Scripts\python.exe -m urban_skin.models.train_universal `
  --manifest data\processed\facade_manifest.json --dataset facade `
  --architecture tiny_unet --output models\facade_tiny_unet_weighted.pt `
  --max-samples 128 --epochs 2 --image-size 128 --batch-size 4 --cpu --mlflow `
  --experiment urban-skin/facade/tiny_unet --run-name facade-normalized-128x2
.\.venv\Scripts\python.exe -m urban_skin.models.evaluate_universal `
  --manifest data\processed\facade_manifest.json `
  --checkpoint models\facade_tiny_unet_weighted.pt --max-samples 108 --mlflow
```

The local facade adapter fix divides COCO polygon pixel coordinates by image
dimensions. Training with an older manifest/checkpoint can produce misleading
results; regenerate the manifest before retraining.

## 6. State the project limits clearly

- The DACL10K, facade, corrosion, and FloodNet experiments use separate labels
  and checkpoints.
- FloodNet is included and trained in short comparisons; RescueNet is excluded
  for storage reasons.
- The local RDD2022 copy does not have a labeled training split. No RDD2022
  detection score is claimed.
- Wall labels are YOLO boxes. Coarse mask conversion is only a segmentation
  compatibility experiment; the YOLO detector code has not been trained in
  this environment.
- Current local training uses CPU. ONNX deployment and a technical report with
  final full-validation results are not claimed as completed.
