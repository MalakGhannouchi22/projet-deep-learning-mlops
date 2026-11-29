# Selected Urban Skin v2 patch improvements

The supplied ZIP was reviewed as source material and was not extracted over the
repository. Its cleanup script was not run.

## Integrated

- **Facade COCO polygons are normalized.** The actual local annotations use
  pixel coordinates (for example, the first inspected 640×640 image had a
  polygon point at `(148.052, 611.084)`). The segmentation loader expects
  coordinates from 0 to 1, so the adapter now divides by each image's width
  and height. The manifest was regenerated and the facade checkpoint was
  retrained using the corrected labels.
- **Polygon ring handling is more general.** Both segmentation loaders now draw
  every ring in an annotation. A scan of the current DACL10K export found
  62,325 polylines and no multi-ring examples, so this is defensive support,
  not a proven explanation for the earlier DACL10K scores.
- **Sequence analysis handles individual bad uploads.** `/analyze` is an alias
  for the existing `/predict/batch` workflow. Invalid images are returned in
  an `errors` list while valid images are still analyzed; server/model errors
  such as a missing checkpoint are still reported as HTTP errors.
- **Prediction masks are visible in the demo.** `POST /predict/visualize`
  returns an image overlay with the standard prediction fields, and sequence
  requests can opt in to per-photo overlays. The frontend displays an overlay
  inspector, supports browser camera capture, and reports browser round-trip
  time separately from model inference latency.
- **Container builds exclude local data.** The backend and frontend now use
  multi-stage Dockerfiles, and `.dockerignore` omits datasets, checkpoints,
  MLflow artifacts, and local environments. Compose configuration validates,
  but image builds remain unverified while the Docker Engine is unavailable.
- **Technical report source added.** `docs/rapport_technique.tex` summarizes
  the measured short-run results and limitations in French. It is not a
  compiled PDF because no LaTeX compiler is installed here.

## Kept from the existing project

- The FloodNet adapter, class mapping, prepared manifest, checkpoint serving,
  and dataset selection in the dashboard remain in place. The supplied ZIP
  does not include FloodNet support.
- Existing PyTorch checkpoints and training/evaluation commands remain
  supported. The current environment does not have OpenCV, ONNX export,
  segmentation-models-pytorch, or Ultralytics installed, so replacing the
  tested path with the ZIP's new ONNX/model-zoo pipeline would require new
  dependencies and retraining before it could be verified.

## Not carried over

- The ZIP's cleanup script removes working project modules and other files.
  It is not part of this workflow and must not be run.
- The ZIP's DACL10K multi-ring bug claim was not observed in the local export.
  The new ring support is harmless, but the earlier zero scores should not be
  attributed to that claim.
- The ZIP's synthetic-data test results and proposed model results are not
  presented as measurements on the local datasets.
