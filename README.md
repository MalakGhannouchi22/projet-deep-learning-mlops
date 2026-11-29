# Urban Skin

Urban Skin is a local research prototype for screening infrastructure photos
for visible damage. It prepares each dataset independently, trains a pixel-wise
segmentation model, evaluates it where labels and a validation split exist,
and serves predictions through a FastAPI API and a React dashboard.

The project is a working end-to-end baseline, not a certified engineering
inspection tool. The current models are small experiments; their scores are
reported honestly below, including zero and weak results. The condition score
and repair priority are heuristic decision-support outputs, not calibrated
structural-safety assessments. The current ranking is not a geospatial or
infrastructure-dependency cascade graph.

## What is implemented

- Independent data adapters and manifests for DACL10K, wall defects, building
  facades, corrosion, and FloodNet.
- Tiny U-Net and Residual U-Net segmentation architectures, class-weighted
  training, and IoU/Dice evaluation.
- MLflow experiments separated by dataset and architecture.
- A FastAPI service that loads local PyTorch checkpoints and supports single
  image and batch predictions, with optional class-colored mask previews.
- A React dashboard for selecting a dataset, uploading up to 40 photos,
  capturing a photo from the browser camera, reviewing class coverage and
  predicted masks, and exporting JSON.
- `POST /analyze` supports photo sequences and reports invalid individual files
  without discarding valid predictions.
- The dashboard reports browser round-trip time separately from model inference
  latency; neither is an accuracy metric.
- Automated Python tests and linting, plus project Docker and DVC configuration.

For a copy-ready demo sequence and a concise record of what was incorporated
from the supplied patch, see [docs/RUNBOOK.md](docs/RUNBOOK.md) and
[docs/CHANGES.md](docs/CHANGES.md).
The French LaTeX technical report source is
[docs/rapport_technique.tex](docs/rapport_technique.tex); it has not been
compiled to PDF because no LaTeX compiler is installed in this environment.

## Dataset status

Every dataset stays in its own folder under `data/`. The adapters generate
manifests in `data/processed/`; they do not merge unrelated class vocabularies.

| Dataset | Local labels/splits | Current use and limits |
| --- | --- | --- |
| **DACL10K** | FiftyOne polygons; 6,935 train / 975 validation / 1,012 testdev; 19 classes | Main bridge/infrastructure segmentation dataset. |
| **Wall defects** | YOLO bounding boxes; 1,416 source images in the training folder | Boxes are converted to coarse rectangular masks for the shared segmentation baseline. A deterministic hardlink-based YOLO train/validation split helper is implemented, but no YOLO model has been trained yet. |
| **Building facade** | COCO polygons; 2,035 train / 108 validation / 83 test; 11 classes | Segmentation of facade and surrounding scene categories; not every category is a defect. |
| **Corrosion condition** | LabelMe/class masks; 396 train / 44 validation; three corrosion severity classes | Existing class-ID masks are used for semantic segmentation. |
| **FloodNet** | Aligned grayscale masks; 1,445 train / 450 validation / 448 test; nine foreground classes | Prepared and trained for small Tiny U-Net and Residual U-Net experiments. Original aligned masks are used, not the differently sized `ColorMasks`. |
| **RDD2022** | Local DatasetNinja copy has a `test` split only | Audited, not trained. A usable labeled train/validation split is needed before detection metrics can be reported. |
| **RescueNet** | Not included | Excluded because of storage constraints. |

Wall labels are bounding boxes, so their rectangular mask conversion does not
give exact defect outlines. The native task is object detection; a YOLO
experiment is prepared in code but remains unrun because the optional
Ultralytics dependency could not be installed reliably in this environment.
RDD2022 is also a detection task and is not trained without local training
labels.

## Model choices

### Tiny U-Net

Tiny U-Net is the lightweight baseline. Its encoder learns visual features
while reducing image size; its decoder restores spatial resolution to predict a
class for each pixel. Skip connections pass fine image details to the decoder.
The model is small enough for quick local CPU experiments and gives a simple
reference point.

### Residual U-Net

Residual U-Net uses residual blocks within a U-Net-style encoder/decoder.
Residual connections help information and gradients pass through the deeper
network. It has more parameters and a larger checkpoint than Tiny U-Net, but
that does not automatically make it more accurate. It must be evaluated on the
same dataset split and training budget.

The current segmentation comparison uses these two models. The source wall
labels are bounding boxes, so a YOLO detector is more faithful to that dataset
than treating boxes as segmentation masks. No YOLO performance is claimed yet.

### Weighted loss

Damage pixels are often much rarer than background pixels. Training uses
inverse-frequency class weights in cross-entropy loss, with bounds to keep rare
classes from dominating. This changes how errors are penalized; it is not a
third model architecture and does not guarantee better validation scores.

## Measured experiments

These are real local validation results from short, deliberately small runs.
They are not leaderboard scores and should not be presented as final model
quality. Evaluation uses the first listed validation records up to the stated
limit, not the complete validation set.

| Dataset | Architecture | Training budget | Validation records evaluated | Mean IoU | Mean Dice |
| --- | --- | ---: | ---: | ---: | ---: |
| DACL10K | Tiny U-Net | 128 samples, 2 epochs | 128 | 0.000000 | 0.000000 |
| DACL10K | Residual U-Net | 128 samples, 2 epochs | 128 | 0.000000 | 0.000000 |
| Building facade | Tiny U-Net | 128 samples, 2 epochs | 108 | 0.058027 | 0.073439 |
| Building facade | Residual U-Net | 128 samples, 2 epochs | 108 | 0.056700 | 0.073100 |
| Corrosion | Tiny U-Net | 128 samples, 2 epochs | 44 | 0.006317 | 0.012554 |
| Corrosion | Residual U-Net | 128 samples, 2 epochs | 44 | 0.350184 | 0.518721 |
| FloodNet | Tiny U-Net | 64 samples, 1 epoch | 64 | 0.068282 | 0.088319 |
| FloodNet | Residual U-Net | 64 samples, 1 epoch | 64 | 0.069069 | 0.089783 |

The corrosion Tiny U-Net result above is from a short comparison checkpoint.
A separate earlier weighted Tiny U-Net run (512 training samples, 5 epochs)
scored IoU `0.368003` and Dice `0.538015` on its recorded validation sample.
Because its training budget differs, it should not be treated as a direct
comparison to the 128-sample runs.

The earlier facade zero scores came from a data-preparation bug: COCO polygon
coordinates were in pixels but the loader expected normalized coordinates.
After correcting the adapter and retraining both models on the same small
budget, their IoU scores were 0.058027 and 0.056700. Both remain weak, so more
training and per-class diagnosis are needed. DACL10K's short-run scores are
still zero; the local label scan did not confirm the patch's multi-ring
explanation. FloodNet's small-run score is also low. Classes absent from an
evaluated subset may have no per-class score; `null` means the class had no
union in that subset.

## Project architecture

```text
data/<dataset>/                     Original, independent datasets
    |
    +-- data audit and format-specific adapters
            |
            +-- data/processed/*_manifest.json
                    |
                    +-- PyTorch dataset and Tiny/Residual U-Net training
                            +-- local models/*.pt checkpoints
                            +-- MLflow metrics, parameters, and artifacts
                                    |
                                    +-- FastAPI single/batch prediction
                                            +-- condition/priority heuristics
                                                    |
                                                    +-- React inspection dashboard
```

| Location | Responsibility |
| --- | --- |
| `src/urban_skin/data/` | Dataset auditing, adapters, normalized manifests, and YOLO split preparation. |
| `src/urban_skin/models/` | Model definitions, training, evaluation, and optional YOLO training. |
| `src/urban_skin/decision/` | Transparent condition-score and priority rules. |
| `backend/app/` | FastAPI routes, request/response schemas, checkpoint loading, and inference. |
| `frontend/` | React/Vite multi-photo upload and inspection summary. |
| `tests/` | API, data preparation, and behavior tests. |
| `data/processed/` | Generated manifests; do not edit by hand. |
| `models/`, `mlruns/` | Local checkpoints and experiment data; not source code. |

The model predicts segmentation labels. The API summarizes predicted pixel
coverage into class percentages and, for supported damage types, a heuristic
condition score and priority. Mean IoU and Dice evaluate segmentation against
ground-truth masks; they are not the same thing as the condition score. The
returned confidence is not calibrated, and facade categories should not be
interpreted as damage severity. The ranking is a per-photo heuristic; no
infrastructure dependency graph or geospatial cascade propagation is
implemented.

## Windows setup in VS Code

Open the repository folder in VS Code and use a PowerShell terminal. The
project uses Python and Node.js. Install dependencies into the project
environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ml]"
Set-Location frontend
npm install
Set-Location ..
```

In VS Code, select `.venv\Scripts\python.exe` using **Python: Select
Interpreter**. The tested local PyTorch environment reported `2.15.0+cpu` and
`torch.cuda.is_available() == False`; training therefore ran on CPU even
though an NVIDIA GPU is present. Use `--cpu` for reproducible commands below.
The optional YOLO dependency is separate: install it with
`.\.venv\Scripts\python.exe -m pip install -e ".[detection]"` only when the
network is stable and you are ready to attempt the detector experiment.

## Prepare the datasets

Create/update the normalized manifests for each segmentation dataset:

```powershell
.\.venv\Scripts\python.exe -m urban_skin.data.prepare `
  --data-dir data\dacl10k `
  --output data\processed\dacl10k_manifest.json

.\.venv\Scripts\python.exe -m urban_skin.data.prepare_datasets walls
.\.venv\Scripts\python.exe -m urban_skin.data.prepare_datasets facade
.\.venv\Scripts\python.exe -m urban_skin.data.prepare_datasets corrosion
.\.venv\Scripts\python.exe -m urban_skin.data.prepare_datasets floodnet
```

The normalized masks map background to class ID 0 and foreground classes to
positive integer IDs. FloodNet uses the original grayscale masks aligned with
the images. Do not substitute the separate, differently sized color-mask
images.

## Train and evaluate

The commands below are quick CPU smoke/comparison runs, not full training.
They use fixed seeds and log to separate dataset/architecture experiments in
MLflow:

```powershell
.\.venv\Scripts\python.exe -m urban_skin.models.train `
  --manifest data\processed\dacl10k_manifest.json `
  --output models\dacl10k_tiny_unet.pt `
  --max-samples 128 --epochs 2 --image-size 128 --batch-size 4 --cpu --mlflow

.\.venv\Scripts\python.exe -m urban_skin.models.train_universal `
  --manifest data\processed\floodnet_manifest.json --dataset floodnet `
  --architecture tiny_unet --output models\floodnet_tiny_unet.pt `
  --max-samples 64 --epochs 1 --image-size 128 --batch-size 2 --cpu --mlflow

.\.venv\Scripts\python.exe -m urban_skin.models.train_universal `
  --manifest data\processed\floodnet_manifest.json --dataset floodnet `
  --architecture residual_unet --output models\floodnet_residual_unet.pt `
  --max-samples 64 --epochs 1 --image-size 128 --batch-size 2 --cpu --mlflow
```

For walls, facade, and corrosion, use `train_universal` with the matching
manifest and `--dataset walls`, `facade`, or `corrosion`. To compare
architectures, hold the dataset, split, sample limits, image size, epochs, and
seed constant; change only `--architecture tiny_unet` to
`--architecture residual_unet`.

Evaluate a checkpoint on its validation split:

```powershell
.\.venv\Scripts\python.exe -m urban_skin.models.evaluate `
  --manifest data\processed\dacl10k_manifest.json `
  --checkpoint models\dacl10k_tiny_unet.pt --max-samples 128 --mlflow

.\.venv\Scripts\python.exe -m urban_skin.models.evaluate_universal `
  --manifest data\processed\floodnet_manifest.json `
  --checkpoint models\floodnet_residual_unet.pt --max-samples 64 --mlflow
```

`--max-samples` limits the first records in the relevant split. For a final
report, increase or remove this limit and record the full validation-set size.
Do not evaluate on the test split during model selection.

### Optional wall YOLO experiment

The helper creates a reproducible 80/20 split from the wall dataset's training
folder using hardlinks (not duplicate image copies). The split is a local
holdout, not an official benchmark:

```powershell
.\.venv\Scripts\python.exe -m urban_skin.data.prepare_yolo `
  --dataset-root "data\Building defect on walls.v4i.yolov8" `
  --output-root data\processed\walls_yolo
.\.venv\Scripts\python.exe -m urban_skin.models.train_yolo `
  --data-yaml data\processed\walls_yolo\data.yaml `
  --epochs 10 --image-size 640 --device cpu
```

Install the optional `detection` extra first. This training command has not
been run in the current environment, so there are no YOLO metrics to report.
The split helper reuses its existing split only when its parameters match;
choose a new output directory if you want a different split.

## Run the API and website

Start the API from the repository root in one VS Code terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

Open <http://127.0.0.1:8000/docs> for the interactive API. Check:

- `GET /health` reports service status and whether the default DACL10K
  checkpoint file is present.
- `GET /model/metadata?dataset=floodnet` reports the selected model and class
  labels.
- `POST /predict` predicts one image.
- `POST /predict/visualize` predicts one image and returns a class-colored
  overlay in `overlay_data_url`, alongside the normal prediction metrics.
- `POST /analyze` (also available as `/predict/batch`) accepts 1–40 images, a
  dataset, and an optional area name, and returns a ranked inspection summary.
  Set `include_overlay=true` to include class-colored previews per photo.
  Individual invalid images are listed in `errors` while valid ones are still
  analyzed. If all uploads are invalid, the API returns HTTP 400.

In a second terminal, start the React app:

```powershell
Set-Location frontend
npm run dev
```

Open <http://localhost:5173>. Select an inspection type, add photos by
drag-and-drop or file selection, or choose **Use camera** from localhost/HTTPS
to capture a photo. Choose **Analyze** to view the model readiness, average
class coverage and condition summary, priority counts, per-photo ranking, and
a selectable class-colored mask preview. Browser round-trip time is shown
separately from inference latency. The dashboard can export the returned
report as JSON. Predicted masks and condition estimates are research outputs
and need professional review.

The default checkpoint paths are under `models/`. The checkpoints are local
artifacts and are not committed to Git. You can override the non-DACL model
paths with `WALLS_MODEL_PATH`, `FACADE_MODEL_PATH`, `CORROSION_MODEL_PATH`, and
`FLOODNET_MODEL_PATH`; use `MODEL_PATH` for DACL10K.

## MLflow, DVC, and validation

Training and evaluation runs use experiments such as:

```text
urban-skin/dacl10k/tiny_unet
urban-skin/dacl10k/residual_unet
urban-skin/corrosion/tiny_unet
urban-skin/corrosion/residual_unet
urban-skin/floodnet/tiny_unet
urban-skin/floodnet/residual_unet
```

Open the local experiment UI:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri .\mlruns --port 5000
```

Then visit <http://127.0.0.1:5000>. Compare runs only within a dataset and
check their parameters before interpreting the metrics. The repository's
current DVC pipeline contains a DACL10K audit stage; it does not yet version
every dataset or reproduce the full model-training matrix. DVC can store a
second copy of large data in its cache, so check free disk space before adding
the large FloodNet folder. Raw data and model checkpoints do not belong in
ordinary Git commits.

Run automated checks before sharing code:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check backend src tests
Set-Location frontend
npm run build
```

The backend and static frontend Dockerfiles use separate build/runtime stages.
`.dockerignore` keeps raw datasets, checkpoints, and local MLflow data out of
the image build context; model files are mounted from `models/` at runtime.
`docker compose config --quiet` passes, but the image build could not be
verified because the local Docker Engine was not running. Start Docker Desktop
and check `docker info` before running `docker compose up --build`. The first
backend build downloads CPU-only PyTorch and needs a working network connection.

## Metrics and technologies

- **Mean IoU:** per-class intersection divided by the union of predicted and
  actual pixels, averaged over classes with a non-empty union. Higher is
  better; zero means no overlap for the evaluated foreground classes.
- **Dice:** twice the intersection divided by predicted plus actual pixels.
  Higher is better and is often useful when damage pixels are sparse.
- **Cross-entropy loss:** optimization objective during training; a falling
  training loss alone does not prove generalization.
- **Condition score / priority:** transparent heuristic calculated from
  predicted coverage for selected damage categories. It is not a learned,
  calibrated safety score.
- **Latency:** API inference duration; it is not a measure of model accuracy.
- **Python, PyTorch, Pillow, NumPy:** data preparation and model training.
- **FastAPI, Pydantic:** validated API and typed result objects.
- **React, Vite:** browser interface and local development server.
- **MLflow, DVC:** local experiment tracking and selected data-pipeline
  versioning.
- **Pytest, Ruff, GitHub Actions:** tests, lint, and automated checks.
- **Docker Compose:** optional local service orchestration.

## Git and project delivery

The normal source workflow is to make focused changes, run the checks above,
and push source code through Git. Keep raw datasets, checkpoints, and local
MLflow artifacts out of regular Git commits. `main` is the presentation-ready
branch; `develop` can integrate changes before they are promoted. Use focused
feature branches for substantial changes, rather than creating a separate
branch for every training run.
