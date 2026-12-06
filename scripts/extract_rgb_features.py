"""Extract per-subfolder mean RGB values from segmented tomato regions."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trained segmentation checkpoint")
    parser.add_argument("--root", required=True, help="Root directory containing one subfolder per fruit/sample")
    parser.add_argument("--output", help="Output XLSX path; defaults to <root>/RGB2.xlsx")
    parser.add_argument("--class-id", type=int, default=1, help="Tomato class ID passed to model inference")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    root_folder = os.path.abspath(args.root)
    output_path = Path(args.output) if args.output else Path(root_folder) / "RGB2.xlsx"
    all_results = []

    for subdir, _, files in os.walk(root_folder):
        if subdir == root_folder:
            continue

        image_files = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
        if not image_files:
            continue

        r_values, g_values, b_values = [], [], []
        for image_file in image_files:
            image_path = os.path.join(subdir, image_file)
            original_image = cv2.imread(image_path)
            if original_image is None:
                continue

            original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
            model_results = model(image_path, retina_masks=True, classes=args.class_id)
            merged_mask = None

            for result in model_results:
                result = result.cpu()
                if result.masks is not None:
                    for mask in result.masks.data:
                        mask_np = (mask * 255).numpy().astype(np.uint8)
                        merged_mask = mask_np if merged_mask is None else np.maximum(merged_mask, mask_np)

            if merged_mask is None:
                continue

            merged_mask_resized = cv2.resize(
                merged_mask,
                (original_image_rgb.shape[1], original_image_rgb.shape[0]),
            )
            masked_image = cv2.bitwise_and(original_image_rgb, original_image_rgb, mask=merged_mask_resized)
            selected = merged_mask_resized > 0
            if np.any(selected):
                r_values.append(masked_image[:, :, 0][selected].mean())
                g_values.append(masked_image[:, :, 1][selected].mean())
                b_values.append(masked_image[:, :, 2][selected].mean())

        has_values = r_values and g_values and b_values
        all_results.append(
            {
                "子文件夹路径": subdir,
                "子文件夹名称": os.path.basename(subdir),
                "R通道平均值": float(np.mean(r_values)) if has_values else None,
                "G通道平均值": float(np.mean(g_values)) if has_values else None,
                "B通道平均值": float(np.mean(b_values)) if has_values else None,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_results).to_excel(output_path, index=False)
    print(f"Mean RGB values saved to: {output_path}")


if __name__ == "__main__":
    main()
