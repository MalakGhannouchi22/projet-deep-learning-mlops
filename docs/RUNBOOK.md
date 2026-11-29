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

## 3. Optional Docker demonstration

The Compose file serves the React production build through Nginx and runs the
FastAPI backend in a separate container. The local `models/` directory is
mounted into the API container; the datasets are not copied into either image.
The Compose configuration has been validated, but the image build has not yet
been verified because the Docker Engine was unavailable in the current
environment.

After starting Docker Desktop and confirming `docker info` works, run from the
repository root:

```powershell
docker compose up --build
```

Open <http://localhost:5173> for the dashboard and
<http://127.0.0.1:8000/docs> for the API. The initial backend image build
downloads CPU-only PyTorch, so allow time and disk space. If the build or
startup fails, use the local Python/Vite workflow above rather than claiming
the container path was verified.

## 4. Demonstrate a photo sequence

1. Select the matching dataset/inspection type in the dashboard.
2. Enter an area name, if useful.
3. Add a few valid JPEG, PNG, or WebP photos (up to 40), or choose **Use
   camera** when running on localhost/HTTPS and allow the browser permission.
4. Choose **Analyze** and show the per-photo ranking, class percentages,
   condition estimates, priority counts, and predicted mask preview.
5. Point out that the browser round-trip time includes upload/response handling,
   while each row's latency measures model inference only.
6. Export the JSON report if a saved example is useful.

The dashboard calls `POST /analyze` with `include_overlay=true`. The standalone
`POST /predict/visualize` endpoint returns the same prediction fields plus a
class-colored JPEG overlay in `overlay_data_url`. The API skips an invalid
image and reports its filename in the response while still analyzing valid
photos. If every image is invalid, the API returns HTTP 400. If the selected
model checkpoint is missing, the API returns HTTP 503 rather than inventing a
prediction.

For a live mask preview, **Corrosion condition** is the strongest measured
option in the available short experiments. The weighted Tiny U-Net's separate
512-sample, 5-epoch run scored IoU 0.368003 and Dice 0.538015; this budget
differs from the other comparisons. DACL10K's short runs scored zero, so show
that as an honest limitation rather than presenting it as a successful model.

Predicted confidence is not calibrated, and condition/priority values are
transparent heuristics, not engineering safety certification. Facade scene
categories are not interpreted as damage severity.

## 5. Explain the experiment results

Open a third terminal and run:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri .\mlruns --port 5000
```

Then open <http://127.0.0.1:5000>. Compare runs within the same dataset and
check each run's sample count, epochs, image size, architecture, and seed
before comparing metrics. A short run is a pipeline demonstration, not a
claim of production accuracy.

## 6. Re-run the corrected facade baseline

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

## 7. State the project limits clearly

- The DACL10K, facade, corrosion, and FloodNet experiments use separate labels
  and checkpoints.
- FloodNet is included and trained in short comparisons; RescueNet is excluded
  for storage reasons.
- The local RDD2022 copy does not have a labeled training split. No RDD2022
  detection score is claimed.
- Wall labels are YOLO boxes. Coarse mask conversion is only a segmentation
  compatibility experiment; the YOLO detector code has not been trained in
  this environment.
- Condition and priority outputs are per-photo heuristics. There is no
  infrastructure dependency graph or geospatial cascade propagation yet.
- Current local training uses CPU. ONNX deployment and a technical report with
  final full-validation results are not claimed as completed.
- The LaTeX report source is `docs/rapport_technique.tex`. A PDF still needs to
  be compiled on a machine with a LaTeX installation.
- Camera capture requires browser permission and a secure context; use
  `localhost` for the local demo. The mask preview is a prediction, not a
  ground-truth annotation, and the browser timing is not model latency.
