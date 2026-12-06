"""Train YOLO11n+NAU or another Ultralytics segmentation configuration."""

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Dataset YAML file")
    parser.add_argument(
        "--model",
        default=str(ROOT / "configs" / "yolo11n-nau-seg.yaml"),
        help="Model YAML or checkpoint",
    )
    parser.add_argument(
        "--weights",
        default="yolo11n-seg.pt",
        help="Initial weights for transfer learning; pass an empty string to disable",
    )
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0", help="CUDA device such as 0, or cpu")
    parser.add_argument("--optimizer", default="Adam")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", default="runs/segmentation")
    parser.add_argument("--name", default="yolo11n-nau")
    parser.add_argument(
        "--no-cos-lr",
        dest="cos_lr",
        action="store_false",
        default=True,
        help="Disable the cosine learning-rate schedule",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    if args.weights:
        model.load(args.weights)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        optimizer=args.optimizer,
        lr0=args.lr0,
        cos_lr=args.cos_lr,
        amp=True,
        iou=0.5,
        seed=args.seed,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
