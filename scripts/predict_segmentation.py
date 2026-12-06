"""Run tomato instance-segmentation inference on images or a directory."""

import argparse

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trained checkpoint")
    parser.add_argument("--source", required=True, help="Image, directory, video, or stream source")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="0", help="CUDA device such as 0, or cpu")
    parser.add_argument("--project", default="runs/prediction")
    parser.add_argument("--name", default="yolo11n-nau")
    parser.add_argument("--retina-masks", action="store_true", help="Return high-resolution masks")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        retina_masks=args.retina_masks,
        save=True,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
