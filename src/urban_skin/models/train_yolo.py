"""Train and track a YOLO detector on the prepared wall-defect split."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def train(args: argparse.Namespace) -> dict[str, object]:
    import mlflow
    import torch
    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})
    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    tracking_uri = args.tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(
            {
                "dataset": "walls",
                "architecture": Path(args.weights).stem,
                "task": "object_detection",
                "weights": args.weights,
                "epochs": args.epochs,
                "image_size": args.image_size,
                "batch_size": args.batch_size,
                "training_fraction": args.fraction,
                "device": device,
                "validation_split": "deterministic holdout from source train split",
            }
        )
        model = YOLO(args.weights)
        metrics = model.train(
            data=str(args.data_yaml),
            epochs=args.epochs,
            imgsz=args.image_size,
            batch=args.batch_size,
            workers=0,
            device=device,
            fraction=args.fraction,
            project=str(args.project),
            name=args.run_name,
            exist_ok=True,
            seed=args.seed,
            plots=False,
            verbose=True,
        )
        results = getattr(metrics, "results_dict", {})
        metric_names = {
            "metrics/precision(B)": "validation_precision",
            "metrics/recall(B)": "validation_recall",
            "metrics/mAP50(B)": "validation_map50",
            "metrics/mAP50-95(B)": "validation_map50_95",
        }
        logged_metrics = {
            metric_names[name]: float(value)
            for name, value in results.items()
            if name in metric_names
        }
        if logged_metrics:
            mlflow.log_metrics(logged_metrics)
        best_path = Path(model.trainer.best)
        if not best_path.is_file():
            raise FileNotFoundError(f"YOLO did not produce its best checkpoint: {best_path}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_path, args.output)
        mlflow.log_artifact(str(args.output))
        summary = {
            "dataset": "walls",
            "architecture": Path(args.weights).stem,
            "device": device,
            "data_yaml": str(args.data_yaml),
            "output": str(args.output),
            "metrics": logged_metrics,
        }
        print(json.dumps(summary, indent=2))
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=Path("data/processed/walls_yolo/data.yaml"),
    )
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--output", type=Path, default=Path("models/walls_yolo11n.pt"))
    parser.add_argument("--project", type=Path, default=Path("artifacts/yolo"))
    parser.add_argument("--run-name", default="walls-yolo11n-baseline")
    parser.add_argument("--experiment", default="urban-skin/walls/yolo11n")
    parser.add_argument("--tracking-uri", default="file:./mlruns")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "0"), default="auto")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
