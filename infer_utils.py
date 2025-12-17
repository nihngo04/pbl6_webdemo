
import os
import torch
import mmcv
import numpy as np
import cv2

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmrotate.models import build_detector
from mmdet.apis import inference_detector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG_FILE = os.path.join(BASE_DIR, "models", "orcnn", "oriented_rcnn_r50_fpn_1x_dota1024_kaggle.py")
CHECKPOINT_FILE = os.path.join(BASE_DIR, "models", "orcnn", "oriented_rcnn_dota1024.pth")

OUTPUT_DIR = os.path.join(BASE_DIR, "static", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = "cpu"  # bạn đang ép CPU để tránh NMS mismatch, giữ nguyên

_MODEL = None

# -----------------------------
# MÀU (HEX) + NHÃN (VN)
# -----------------------------
# CLASS_COLOR_MAP = {
#     "plane":              "#1F77B4",
#     "baseball-diamond":   "#FF7F0E",
#     "bridge":             "#2CA02C",
#     "ground-track-field": "#D62728",
#     "small-vehicle":      "#9467BD",
#     "large-vehicle":      "#8C564B",
#     "ship":               "#E377C2",
#     "tennis-court":       "#7F7F7F",
#     "basketball-court":   "#BCBD22",
#     "storage-tank":       "#17BECF",
#     "soccer-ball-field":  "#AEC7E8",
#     "roundabout":         "#FFBB78",
#     "harbor":             "#98DF8A",
#     "swimming-pool":      "#FF9896",
#     "helicopter":         "#C5B0D5",
# }
# High-contrast (Kelly-inspired) – tách biệt rõ, không quá nhạt
CLASS_COLOR_MAP = {
    "plane":              "#FFB300",  # Vivid Yellow
    "baseball-diamond":   "#803E75",  # Strong Purple
    "bridge":             "#FF6800",  # Vivid Orange
    "ground-track-field": "#A6BDD7",  # Very Light Blue (vẫn rõ, nhưng nếu bạn muốn đậm hơn đổi thành #1F78B4)
    "small-vehicle":      "#C10020",  # Vivid Red
    "large-vehicle":      "#CEA262",  # Grayish Yellow
    "ship":               "#817066",  # Medium Gray
    "tennis-court":       "#007D34",  # Vivid Green
    "basketball-court":   "#F6768E",  # Strong Purplish Pink
    "storage-tank":       "#00538A",  # Strong Blue
    "soccer-ball-field":  "#FF7A5C",  # Coral (đậm)
    "roundabout":         "#53377A",  # Deep Violet
    "harbor":             "#B32851",  # Strong Reddish Purple
    "swimming-pool":      "#7F180D",  # Strong Cyan 7F180D
    "helicopter":         "#00A6B6",  # Dark Red-Brown
}


VN_LABEL_MAP = {
    "plane":              "Máy bay",
    "baseball-diamond":   "Sân bóng chày",
    "bridge":             "Cầu",
    "ground-track-field": "Sân điền kinh",
    "small-vehicle":      "Xe nhỏ",
    "large-vehicle":      "Xe lớn",
    "ship":               "Tàu / Thuyền",
    "tennis-court":       "Sân tennis",
    "basketball-court":   "Sân bóng rổ",
    "storage-tank":       "Bồn chứa",
    "soccer-ball-field":  "Sân bóng đá",
    "roundabout":         "Vòng xuyến",
    "harbor":             "Cảng",
    "swimming-pool":      "Bể bơi",
    "helicopter":         "Trực thăng",
}


def get_class_color_map():
    """Dùng trong Flask để render legend."""
    return CLASS_COLOR_MAP


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """#RRGGBB -> (B,G,R) int"""
    hex_color = hex_color.strip()
    if not hex_color.startswith("#") or len(hex_color) != 7:
        return (0, 255, 0)  # fallback xanh lá
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    return (b, g, r)


def _obb_to_poly_np(obbs: np.ndarray) -> np.ndarray:
    """
    obbs: (N,5) = [xc, yc, w, h, angle]
    return polys: (N,8) = [x1,y1,x2,y2,x3,y3,x4,y4]
    Robust: nếu angle có vẻ là độ (|a|>3.2) -> đổi sang rad.
    """
    obbs = np.asarray(obbs, dtype=np.float32)
    if obbs.size == 0:
        return np.zeros((0, 8), dtype=np.float32)

    x = obbs[:, 0]
    y = obbs[:, 1]
    w = obbs[:, 2]
    h = obbs[:, 3]
    a = obbs[:, 4]

    # đoán đơn vị góc
    if np.max(np.abs(a)) > 3.2:
        a = np.deg2rad(a)

    cos = np.cos(a)
    sin = np.sin(a)

    wx = 0.5 * w
    hy = 0.5 * h

    # 4 góc theo thứ tự (dx,dy)
    dx = np.stack([ wx, -wx, -wx,  wx], axis=1)  # (N,4)
    dy = np.stack([ hy,  hy, -hy, -hy], axis=1)  # (N,4)

    px = dx * cos[:, None] - dy * sin[:, None] + x[:, None]
    py = dx * sin[:, None] + dy * cos[:, None] + y[:, None]

    polys = np.stack([px, py], axis=2).reshape(-1, 8)  # (N,8)
    return polys


def _extract_bbox_result(result):
    """
    inference_detector có thể trả:
      - list[num_classes] of np.ndarray
      - hoặc (bbox_result, segm_result)
    """
    if isinstance(result, tuple):
        return result[0]
    return result


def load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    if not os.path.exists(CONFIG_FILE):
        raise FileNotFoundError(f"Không tìm thấy CONFIG_FILE: {CONFIG_FILE}")
    if not os.path.exists(CHECKPOINT_FILE):
        raise FileNotFoundError(f"Không tìm thấy CHECKPOINT_FILE: {CHECKPOINT_FILE}")

    cfg = Config.fromfile(CONFIG_FILE)

    # disable pretrained
    if hasattr(cfg.model, "pretrained"):
        cfg.model.pretrained = None
    if "pretrained" in cfg.model:
        cfg.model["pretrained"] = None

    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    checkpoint = load_checkpoint(model, CHECKPOINT_FILE, map_location="cpu")

    # classes
    if "meta" in checkpoint and "CLASSES" in checkpoint["meta"]:
        model.CLASSES = checkpoint["meta"]["CLASSES"]
    else:
        model.CLASSES = (
            "plane", "baseball-diamond", "bridge", "ground-track-field",
            "small-vehicle", "large-vehicle", "ship", "tennis-court",
            "basketball-court", "storage-tank", "soccer-ball-field",
            "roundabout", "harbor", "swimming-pool", "helicopter"
        )

    model.to(DEVICE)
    model.eval()
    model.cfg = cfg

    _MODEL = model
    print(f"[infer_utils] Model loaded on {DEVICE}")
    return _MODEL


def run_inference(image_path: str, score_thr: float = 0.3):
    """
    Return:
      - result (raw)
      - rel_path (ảnh output)
      - legend_items: list[{name,label,color}]
        (màu chắc chắn khớp bbox vì cùng lấy CLASS_COLOR_MAP)
    """
    model = load_model()

    img = mmcv.imread(image_path)  # BGR uint8
    result = inference_detector(model, img)
    bbox_result = _extract_bbox_result(result)

    vis = img.copy()
    present = set()

    for cls_idx, cls_name in enumerate(model.CLASSES):
        if cls_idx >= len(bbox_result):
            continue

        dets = bbox_result[cls_idx]
        if dets is None or len(dets) == 0:
            continue

        dets = np.asarray(dets)
        # support: (N,6) obb+score OR (N,9) poly+score OR (N,8) poly(no score)
        if dets.shape[1] == 6:
            polys = _obb_to_poly_np(dets[:, :5])
            scores = dets[:, 5]
        elif dets.shape[1] == 9:
            polys = dets[:, :8]
            scores = dets[:, 8]
        elif dets.shape[1] == 8:
            polys = dets[:, :8]
            scores = np.ones((dets.shape[0],), dtype=np.float32)
        else:
            # format lạ -> bỏ qua
            continue

        keep = scores >= score_thr
        if not np.any(keep):
            continue

        present.add(cls_name)
        color_hex = CLASS_COLOR_MAP.get(cls_name, "#00FF00")
        color_bgr = _hex_to_bgr(color_hex)

        for poly, sc in zip(polys[keep], scores[keep]):
            pts = poly.reshape(4, 2).astype(np.int32)
            cv2.polylines(vis, [pts], True, color_bgr, 3, lineType=cv2.LINE_AA)

            # text (tuỳ chọn): để ngắn gọn, chỉ ghi score
            x = int(np.min(pts[:, 0]))
            y = int(np.min(pts[:, 1]))
            txt = f"{sc:.2f}"
            cv2.putText(
                vis, txt, (x, max(y - 4, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA
            )

    # save
    file_name = os.path.basename(image_path)
    out_path = os.path.join(OUTPUT_DIR, f"vis_{file_name}")
    mmcv.imwrite(vis, out_path)

    # legend items: chỉ hiện class xuất hiện (gọn hơn)
    legend_items = []
    for cls_name in model.CLASSES:
        if cls_name in present:
            legend_items.append({
                "name_en": cls_name,
                "name_vi": VN_LABEL_MAP.get(cls_name, cls_name),
                "color": CLASS_COLOR_MAP.get(cls_name, "#00FF00"),
            })


    rel_path = os.path.relpath(out_path, BASE_DIR).replace("\\", "/")
    return result, rel_path, legend_items
#-------------------------------------------------------------