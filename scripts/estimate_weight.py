import argparse
import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog, QHBoxLayout,
    QVBoxLayout, QMessageBox, QTextEdit
)

from ultralytics import YOLO


# =========================
# 1) 配置区
# =========================
MODEL_PATH = "weights/best.pt"

# None 表示启动后通过界面选择图片目录；也可由 --img-dir 指定。
IMG_DIR = None
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# 番茄单类分割模型使用 [0]；多类模型按实际类别 id 设置；不过滤填 None。
TARGET_CLASS_IDS = [1, 2, 3]

CONF_THRES = 0.25
IMG_SIZE = 640
MIN_AREA_PX = 50

# 显示透明度：越小越透明，越能看清原图。
MASK_ALPHA = 0.20
SELECTED_MASK_ALPHA = 0.40

# 体积流程：选中 mask -> 凸包 -> 沿长轴旋转体积，单位 px³。
USE_CONVEX_HULL = True

# 论文拟合公式：W = k·V_px3 + b。默认值与原始实验代码一致。
WEIGHT_K = 7.698e-8
WEIGHT_B = 5.723

# 点击选中的番茄会追加写入这个 CSV。
OUT_CSV = Path("outputs/selected_tomato_volume_weight.csv")


# =========================
# 2) 体积计算
# =========================
def convex_hull_mask(mask: np.ndarray) -> np.ndarray:
    """
    对单个实例 mask 求最大外轮廓凸包，并返回填充后的凸包 mask。
    """
    m = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return m.astype(bool)

    c = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(c)

    hull_m = np.zeros_like(m, dtype=np.uint8)
    cv2.fillConvexPoly(hull_m, hull, 1)
    return hull_m.astype(bool)


def volume_from_mask_revolution_px3(mask: np.ndarray) -> float:
    """
    沿 mask 长轴做旋转体积，单位 px³：
    V = Σ π · r_i² · Δu，像素坐标下 Δu = 1。
    """
    ys, xs = np.where(mask > 0)
    if len(xs) < 20:
        return 0.0

    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    X = pts - pts.mean(axis=0)

    cov = np.cov(X.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]

    v_long = eigvecs[:, order[0]]    # 长轴
    v_short = eigvecs[:, order[1]]   # 垂直长轴

    u = X @ v_long
    v = X @ v_short
    u_idx = np.floor(u - u.min()).astype(int)

    V_px3 = 0.0
    for k in np.unique(u_idx):
        vv = v[u_idx == k]
        if len(vv) < 1:
            continue
        width = vv.max() - vv.min() + 1.0
        r = width / 2.0
        V_px3 += np.pi * r * r

    return float(V_px3)


def volume_and_weight_from_instance(inst: dict):
    """
    返回：V_px3, weight_g
    """
    if USE_CONVEX_HULL:
        vol_mask = convex_hull_mask(inst["mask"])
    else:
        vol_mask = inst["mask"]

    V_px3 = volume_from_mask_revolution_px3(vol_mask)
    weight_g = WEIGHT_K * V_px3 + WEIGHT_B
    return V_px3, weight_g


# =========================
# 3) 可点击图像标签
# =========================
class ClickableLabel(QLabel):
    clicked = Signal(int, int)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return

        pm = self.pixmap()
        if pm is None or pm.isNull():
            return

        p = event.position().toPoint()

        # QLabel 居中显示 pixmap：把 label 坐标转成 pixmap 坐标
        off_x = round((self.width() - pm.width()) / 2)
        off_y = round((self.height() - pm.height()) / 2)

        x = p.x() - off_x
        y = p.y() - off_y

        if 0 <= x < pm.width() and 0 <= y < pm.height():
            self.clicked.emit(x, y)

        super().mousePressEvent(event)


# =========================
# 4) 主界面
# =========================
class TomatoSegGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("番茄凸包旋转体积估重")

        self.model = None

        self.img_paths = []
        self.img_idx = -1
        self.current_path = None

        self.img_bgr = None
        self.instances = []
        self.selected_idx = -1
        self.display_scale_x = 1.0
        self.display_scale_y = 1.0

        self.clicked_rows = []
        self.clicked_keys = set()

        self.image_label = ClickableLabel("选择图片目录后开始")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(980, 620)
        self.image_label.setStyleSheet("background:#222; color:#ddd;")
        self.image_label.clicked.connect(self.on_image_clicked)

        self.btn_dir = QPushButton("选择图片目录")
        self.btn_dir.clicked.connect(self.choose_image_dir)

        self.btn_prev = QPushButton("上一张")
        self.btn_prev.clicked.connect(lambda: self.goto_image(self.img_idx - 1))

        self.btn_next = QPushButton("下一张")
        self.btn_next.clicked.connect(lambda: self.goto_image(self.img_idx + 1))

        self.btn_clear = QPushButton("清除当前选择")
        self.btn_clear.clicked.connect(self.clear_selection)

        self.btn_save = QPushButton("手动保存CSV")
        self.btn_save.clicked.connect(self.save_clicked_csv)

        self.info = QTextEdit()
        self.info.setReadOnly(True)
        self.info.setMaximumWidth(380)
        self.info.setPlaceholderText(
            "点击图中的番茄后，导出：\n"
            "image_name, mask_area_px, volume_px3, weight_g"
        )

        left = QVBoxLayout()
        left.addWidget(self.btn_dir)
        left.addWidget(self.btn_prev)
        left.addWidget(self.btn_next)
        left.addWidget(self.btn_clear)
        left.addWidget(self.btn_save)
        left.addWidget(self.info)
        left.addStretch(1)

        root = QHBoxLayout()
        root.addLayout(left)
        root.addWidget(self.image_label, stretch=1)
        self.setLayout(root)

        if IMG_DIR is not None:
            self.load_image_dir(Path(IMG_DIR))

    def ensure_model(self):
        if self.model is None:
            if not Path(MODEL_PATH).exists():
                raise FileNotFoundError(f"模型不存在：{MODEL_PATH}")
            self.model = YOLO(MODEL_PATH)

    def choose_image_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择图片目录")
        if d:
            self.load_image_dir(Path(d))

    def load_image_dir(self, img_dir: Path):
        if not img_dir.exists():
            QMessageBox.warning(self, "目录不存在", str(img_dir))
            return

        self.img_paths = sorted([
            p for p in img_dir.rglob("*")
            if p.suffix.lower() in IMG_EXTS
        ])
        self.img_idx = -1

        if len(self.img_paths) == 0:
            self.img_bgr = None
            self.instances = []
            self.selected_idx = -1
            self.info.setPlainText(f"目录下没有图片：{img_dir}")
            return

        self.goto_image(0)

    def goto_image(self, idx: int):
        if not self.img_paths:
            return
        if idx < 0 or idx >= len(self.img_paths):
            return

        try:
            self.ensure_model()
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", str(e))
            return

        self.img_idx = idx
        path = self.img_paths[idx]
        self.current_path = path

        img = cv2.imread(str(path))
        if img is None:
            self.info.setPlainText(f"读取失败：{path}")
            return

        self.img_bgr = img
        self.instances = self.infer_instances(img)
        self.selected_idx = -1
        self.update_display()

        self.info.setPlainText(
            f"当前：{idx + 1}/{len(self.img_paths)}\n"
            f"文件：{path.name}\n"
            f"检测到 {len(self.instances)} 个番茄实例。\n"
            f"点击选中后自动写入CSV。"
        )

    def infer_instances(self, img_bgr):
        h, w = img_bgr.shape[:2]
        res = self.model.predict(
            source=img_bgr,
            imgsz=IMG_SIZE,
            conf=CONF_THRES,
            verbose=False
        )[0]

        if res.masks is None or len(res.masks) == 0:
            return []

        masks = res.masks.data.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.ones(len(masks))
        clss = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.zeros(len(masks), dtype=int)

        instances = []
        for i, m in enumerate(masks):
            cls_id = int(clss[i])
            if TARGET_CLASS_IDS is not None and cls_id not in TARGET_CLASS_IDS:
                continue

            mb = (m > 0.5)
            if mb.shape != (h, w):
                mb = cv2.resize(mb.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

            area_px = int(mb.sum())
            if area_px < MIN_AREA_PX:
                continue

            ys, xs = np.where(mb)
            if len(xs) == 0:
                continue

            instances.append({
                "mask": mb,
                "cls": cls_id,
                "conf": float(confs[i]) if i < len(confs) else 1.0,
                "area_px": area_px,
                "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                "volume_px3": None,
                "weight_g": None,
            })

        instances.sort(key=lambda x: x["area_px"], reverse=True)
        return instances

    def on_image_clicked(self, x, y):
        if self.img_bgr is None or len(self.instances) == 0:
            return

        ox = int(x * self.display_scale_x)
        oy = int(y * self.display_scale_y)

        h, w = self.img_bgr.shape[:2]
        if ox < 0 or oy < 0 or ox >= w or oy >= h:
            return

        hit = [i for i, inst in enumerate(self.instances) if inst["mask"][oy, ox]]
        if hit:
            self.selected_idx = sorted(hit, key=lambda i: self.instances[i]["area_px"])[0]
        else:
            best_i, best_d = -1, 1e18
            for i, inst in enumerate(self.instances):
                ys, xs = np.where(inst["mask"])
                if len(xs) == 0:
                    continue
                cx, cy = xs.mean(), ys.mean()
                d = (cx - ox) ** 2 + (cy - oy) ** 2
                if d < best_d:
                    best_i, best_d = i, d
            self.selected_idx = best_i if best_i >= 0 and best_d <= 50 ** 2 else -1

        if self.selected_idx >= 0:
            inst = self.instances[self.selected_idx]
            V_px3, weight_g = volume_and_weight_from_instance(inst)
            inst["volume_px3"] = V_px3
            inst["weight_g"] = weight_g

            img_name = self.current_path.name if self.current_path is not None else ""
            key = (img_name, self.selected_idx, inst["area_px"], inst["bbox"])

            if key not in self.clicked_keys:
                self.clicked_keys.add(key)
                self.clicked_rows.append({
                    "image_name": img_name,
                    "mask_area_px": int(inst["area_px"]),
                    "volume_px3": float(V_px3),
                    "weight_g": float(weight_g),
                })
                self.save_clicked_csv()

        self.show_selected_info()
        self.update_display()

    def save_clicked_csv(self):
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.clicked_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    def clear_selection(self):
        self.selected_idx = -1
        self.info.setPlainText(
            "已清除当前选择。\n"
            "注意：不会清空已经写入CSV的点击记录。"
        )
        self.update_display()

    def show_selected_info(self):
        if self.selected_idx < 0 or self.selected_idx >= len(self.instances):
            self.info.setPlainText("未选中番茄。")
            return

        inst = self.instances[self.selected_idx]
        x1, y1, x2, y2 = inst["bbox"]
        img_name = self.current_path.name if self.current_path is not None else ""

        self.info.setPlainText(
            f"当前图片：{img_name}\n"
            f"选中番茄：#{self.selected_idx + 1}\n"
            f"类别 id：{inst['cls']}\n"
            f"置信度：{inst['conf']:.3f}\n"
            f"掩膜面积：{inst['area_px']} px\n"
            f"凸包旋转体积：{inst.get('volume_px3', 0.0):.3f} px³\n"
            f"估测重量：{inst.get('weight_g', 0.0):.2f} g\n"
            f"外接框：({x1}, {y1}, {x2}, {y2})\n"
            f"CSV：{OUT_CSV}\n"
            f"累计记录：{len(self.clicked_rows)} 条"
        )

    def update_display(self):
        if self.img_bgr is None:
            return

        vis = self.img_bgr.copy()
        h, w = vis.shape[:2]

        palette = [
            (80, 160, 255), (80, 220, 120), (255, 190, 80),
            (220, 120, 255), (120, 240, 240), (255, 120, 160),
            (170, 255, 120), (255, 140, 60)
        ]

        for i, inst in enumerate(self.instances):
            mask = inst["mask"]
            color = palette[i % len(palette)]

            alpha = MASK_ALPHA if i != self.selected_idx else SELECTED_MASK_ALPHA
            vis[mask] = (vis[mask] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)

            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                c = max(contours, key=cv2.contourArea)
                cv2.drawContours(
                    vis, [c], -1,
                    (0, 0, 255) if i == self.selected_idx else (255, 255, 255),
                    4 if i == self.selected_idx else 2
                )

            # 选中番茄额外画黄色凸包轮廓，即体积计算所用的外边界
            if i == self.selected_idx and USE_CONVEX_HULL:
                hm = convex_hull_mask(mask).astype(np.uint8)
                hull_contours, _ = cv2.findContours(
                    hm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if hull_contours:
                    hc = max(hull_contours, key=cv2.contourArea)
                    cv2.drawContours(vis, [hc], -1, (0, 255, 255), 2)

            ys, xs = np.where(mask)
            if len(xs) > 0:
                cx, cy = int(xs.mean()), int(ys.mean())
                txt = f"#{i + 1}"
                cv2.putText(
                    vis, txt, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 4, cv2.LINE_AA
                )
                cv2.putText(
                    vis, txt, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA
                )

        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)

        disp_w = 1000
        disp_h = int(h * disp_w / w)
        if disp_h > 720:
            disp_h = 720
            disp_w = int(w * disp_h / h)

        pix = pix.scaled(disp_w, disp_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.display_scale_x = w / pix.width()
        self.display_scale_y = h / pix.height()

        self.image_label.setPixmap(pix)
        self.image_label.resize(pix.size())


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive single-fruit weight estimation from instance masks")
    parser.add_argument("--model", default=MODEL_PATH, help="Trained YOLO11n+NAU segmentation checkpoint")
    parser.add_argument("--img-dir", default=None, help="Optional image directory to load at startup")
    parser.add_argument("--output-csv", default=str(OUT_CSV), help="CSV output path")
    parser.add_argument(
        "--class-ids",
        type=int,
        nargs="*",
        default=TARGET_CLASS_IDS,
        help="Class IDs to retain; use 0 for a single-class model or no values to disable filtering",
    )
    parser.add_argument("--conf", type=float, default=CONF_THRES)
    parser.add_argument("--imgsz", type=int, default=IMG_SIZE)
    parser.add_argument("--weight-k", type=float, default=WEIGHT_K, help="Slope of W = k * V_px3 + b")
    parser.add_argument("--weight-b", type=float, default=WEIGHT_B, help="Intercept of W = k * V_px3 + b")
    parser.add_argument("--no-convex-hull", dest="use_convex_hull", action="store_false", default=True)
    return parser.parse_args()


def main():
    global MODEL_PATH, IMG_DIR, OUT_CSV, TARGET_CLASS_IDS
    global CONF_THRES, IMG_SIZE, WEIGHT_K, WEIGHT_B, USE_CONVEX_HULL

    args = parse_args()
    MODEL_PATH = args.model
    IMG_DIR = args.img_dir
    OUT_CSV = Path(args.output_csv)
    TARGET_CLASS_IDS = args.class_ids or None
    CONF_THRES = args.conf
    IMG_SIZE = args.imgsz
    WEIGHT_K = args.weight_k
    WEIGHT_B = args.weight_b
    USE_CONVEX_HULL = args.use_convex_hull

    app = QApplication(sys.argv)
    win = TomatoSegGUI()
    win.resize(1320, 780)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
