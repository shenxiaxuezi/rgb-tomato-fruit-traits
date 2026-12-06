# RGB Tomato Fruit Traits

Code associated with the manuscript **“RGB-based non-destructive measurement of greenhouse tomato fruit traits using high-fidelity segmentation.”**

This repository contains the modified Ultralytics implementation and the currently supplied entry points for:

- YOLO11n+NAU instance segmentation across tomato maturity stages;
- RGB feature extraction from segmented fruit regions; and
- interactive single-fruit weight estimation using convex-hull reconstruction and the disk-slicing method.

## Model naming

The paper and the original experimental code use different names for the same model:

| Paper name | Original code/run name | Release configuration |
|---|---|---|
| YOLO11n+NAU | YOLO11n-Dcgs2; `yolo11-seg_Dcsc.yaml` | `configs/yolo11n-nau-seg.yaml` |
| YOLO11n+NAU* | Same architecture with a learning-rate restart strategy | Same architecture; restart schedule not included in this snapshot |

NAU replaces downsampling convolutions with DWConv and uses C3k2_GsConv blocks in the backbone and head. The original model configuration remains at `ultralytics/cfg/models/11/yolo11-seg_Dcsc.yaml` for traceability.

## Repository layout

```text
configs/
  dataset.example.yaml       Dataset YAML template
  yolo11n-nau-seg.yaml       Canonical YOLO11n+NAU configuration
scripts/
  train_segmentation.py      Model training
  validate_segmentation.py   Validation on a selected dataset split
  predict_segmentation.py    Image or directory inference
  extract_rgb_features.py    Per-subfolder RGB feature extraction
  estimate_weight.py         Interactive single-fruit weight estimation
ultralytics/                 Modified Ultralytics source, based on version 8.3.20
```

## Installation

Python 3.8 or later is required. Install an appropriate PyTorch build for your CUDA platform first by following the [official PyTorch instructions](https://pytorch.org/get-started/locally/). Then run from the repository root:

```bash
pip install -e .
pip install -r requirements.txt
```

The local modified `ultralytics` package must be used rather than an unmodified upstream installation. The model configuration was successfully built during packaging with Python 3.12 and PyTorch 2.8; full training and inference were not rerun because the original dataset and trained checkpoint were not supplied.

## Data and weights

The dataset and trained weights are not included. Place local data outside the repository and copy `configs/dataset.example.yaml` to a writable location. Update its paths and class order to match the annotation files exactly.

The expected YOLO segmentation layout is:

```text
dataset/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
```

For inference and weight estimation, provide the trained `best.pt` checkpoint explicitly. Do not commit datasets, experiment outputs, or checkpoints to Git.

## Train YOLO11n+NAU

```bash
python scripts/train_segmentation.py \
  --data /path/to/dataset.yaml \
  --model configs/yolo11n-nau-seg.yaml \
  --weights yolo11n-seg.pt \
  --epochs 400 \
  --batch 32 \
  --imgsz 640 \
  --optimizer Adam \
  --device 0
```

Use `--device cpu` for CPU execution or `--weights ""` to train without loading initial weights. The defaults reflect the supplied manuscript settings where available: 400 epochs, batch size 32, image size 640, Adam optimizer, cosine learning-rate scheduling, and automatic mixed precision.

## Validate and predict

```bash
python scripts/validate_segmentation.py \
  --model /path/to/best.pt \
  --data /path/to/dataset.yaml \
  --split test \
  --device 0

python scripts/predict_segmentation.py \
  --model /path/to/best.pt \
  --source /path/to/images \
  --conf 0.25 \
  --retina-masks \
  --device 0
```

Outputs are written below `runs/`, which is excluded from version control.

## Extract RGB features

Each fruit or sample should have a separate subfolder containing its images. The script merges the selected tomato masks within each image, calculates mean RGB values, and then averages those values within each subfolder.

```bash
python scripts/extract_rgb_features.py \
  --model /path/to/best.pt \
  --root /path/to/sample_folders \
  --class-id 1 \
  --output /path/to/RGB2.xlsx
```

The default class ID of `1` preserves the original experimental script. Change it to match your trained model. Output column names remain compatible with the original script.

## Estimate single-fruit weight

```bash
python scripts/estimate_weight.py \
  --model /path/to/best.pt \
  --img-dir /path/to/images \
  --class-ids 1 2 3 \
  --output-csv outputs/selected_tomato_volume_weight.csv
```

For a single-class model, use `--class-ids 0`. To disable class filtering, supply `--class-ids` with no values. Omit `--img-dir` to choose the image directory in the GUI.

After selecting a fruit by clicking its mask, the program:

1. optionally reconstructs the mask with its convex hull;
2. determines the principal axis from mask coordinates;
3. estimates volume by summing disk volumes along that axis; and
4. calculates weight as `W = k × V_px3 + b`.

The supplied calibration is retained exactly: `k = 7.698e-8` and `b = 5.723`. Override these values with `--weight-k` and `--weight-b` when using a different calibration. Because the volume is expressed in pixel units, the calibration is acquisition-protocol specific; image resolution, camera distance, cultivar, and imaging geometry must be consistent when applying it.

The GUI writes `image_name`, `mask_area_px`, `volume_px3`, and `weight_g` to the selected CSV file.

## Reported results

The manuscript reports the following values; packaging did not independently regenerate them:

| Result | Reported value |
|---|---:|
| YOLO11n+NAU* precision | 84.6% |
| YOLO11n+NAU* recall | 85.9% |
| YOLO11n+NAU* F1 score | 84.71% |
| YOLO11n+NAU* mAP@0.5 | 89.8% |
| YOLO11n+NAU* computational cost | 8.2 GFLOPs |
| YOLO11n+NAU* parameters | 2.0 M |
| Large-fruited tomato weight MAE | 1.69 g fruit⁻¹ |
| Cherry tomato weight MAE | 1.29 g fruit⁻¹ |

## Scope of this source snapshot

This snapshot includes the supplied segmentation, RGB extraction, and single-fruit weight-estimation code. The R scripts for quality-trait regression and a complete learning-rate-restart training entry point were not present in the supplied archive and are therefore not claimed as included. A full reproduction of YOLO11n+NAU* additionally requires the exact restart hyperparameters.

## Citation

Ke Zhang, Aoxue Shen, Ruocheng Gao, Hong Cheng, Jie Zhu, Guan Pang, Yu Wang, Xia Yao, Pei Zhang, and Jin Sun (2026). **RGB-based non-destructive measurement of greenhouse tomato fruit traits using high-fidelity segmentation.** *Plants*.

Update this citation with the final article number and DOI when preparing the public release.

## License and attribution

This repository contains modified Ultralytics YOLO source code and retains the original **AGPL-3.0** license in `LICENSE`. Ultralytics copyright and source notices must be preserved. The GSConv implementation comments retain the original implementation reference. See [Ultralytics](https://github.com/ultralytics/ultralytics) for the upstream project.
