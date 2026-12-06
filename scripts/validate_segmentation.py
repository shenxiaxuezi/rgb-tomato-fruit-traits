"""Validate a trained tomato instance-segmentation checkpoint."""

import argparse

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trained checkpoint, for example weights/best.pt")
    parser.add_argument("--data", required=True, help="Dataset YAML file")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="0", help="CUDA device such as 0, or cpu")
    parser.add_argument("--project", default="runs/validation")
    parser.add_argument("--name", default="yolo11n-nau")
    parser.add_argument("--save", action="store_true", help="Save rendered validation predictions")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    metrics = model.val(
        data=args.data,
        split=args.split,
        batch=args.batch,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=args.save,
        project=args.project,
        name=args.name,
    )

    f1_scores = metrics.box.f1
    if len(f1_scores):
        print("Mean box F1 score:", round(float(sum(f1_scores) / len(f1_scores)), 4))


if __name__ == "__main__":
    main()
