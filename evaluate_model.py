"""
Isolated Vein Segmentation Evaluation Script (Read-Only on CUBITAL, outside frontend/ and backend/).
Computes Dice, IoU, Precision, Recall, Sensitivity, and False-Positive Rate (FPR)
for CUBITAL's pretrained U-Net on:
  1) CUBITAL's subset.zip (all 10 images or held-out split)
  2) An independent external binary-mask dataset (e.g., U-DAVIS or full CUBITAL test split)
"""

import argparse
import json
import os
import tempfile
import zipfile
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CUBITAL_DIR = os.path.join(BASE_DIR, "CUBITAL")
DEFAULT_MODEL_PATH = os.path.join(CUBITAL_DIR, "edgeai", "models", "unet_multi")
SUBSET_ZIP_PATH = os.path.join(CUBITAL_DIR, "images", "subset.zip")
IMAGE_SIZE = 512


def preprocess_for_cubital(img_bgr: np.ndarray, apply_clahe: bool = True) -> np.ndarray:
    """Match CUBITAL's exact crop (540:1620 on 1920x1080) + CLAHE + 512x512 + [-1, 1]."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    h, w = gray.shape
    if w == 1920 and h == 1080:
        gray = gray[:, 540:1620]
    elif w > h:
        x0 = (w - h) // 2
        gray = gray[:, x0 : x0 + h]
    elif h > w:
        y0 = (h - w) // 2
        gray = gray[y0 : y0 + w, :]
    resized = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 127.5) - 1.0


def preprocess_binary_mask(mask_img: np.ndarray, vein_pixel_value: int = None) -> np.ndarray:
    """Match CUBITAL's exact crop + nearest-neighbor resize to 512x512."""
    if mask_img.ndim == 3:
        mask_img = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
    h, w = mask_img.shape
    if w == 1920 and h == 1080:
        mask_img = mask_img[:, 540:1620]
    elif w > h:
        x0 = (w - h) // 2
        mask_img = mask_img[:, x0 : x0 + h]
    elif h > w:
        y0 = (h - w) // 2
        mask_img = mask_img[y0 : y0 + w, :]
    resized = cv2.resize(mask_img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
    if vein_pixel_value is not None:
        return (resized == vein_pixel_value).astype(np.uint8)
    return (resized > 0).astype(np.uint8)


def compute_binary_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Compute Dice, IoU, Precision, Recall, Sensitivity, and False-Positive Rate."""
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)

    tp = float(np.logical_and(pred_b, gt_b).sum())
    fp = float(np.logical_and(pred_b, ~gt_b).sum())
    fn = float(np.logical_and(~pred_b, gt_b).sum())
    tn = float(np.logical_and(~pred_b, ~gt_b).sum())

    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "false_positive_rate": fpr,
    }


def hysteresis_predict(vein_prob: np.ndarray, hi: float = 0.35, lo: float = 0.18) -> np.ndarray:
    strong = (vein_prob >= hi).astype(np.uint8)
    weak = (vein_prob >= lo).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(weak, connectivity=8)
    if num_labels <= 1:
        return strong
    keep = np.unique(labels[strong == 1])
    keep = keep[keep > 0]
    return np.isin(labels, keep).astype(np.uint8)


def load_cubital_subset_pairs(tmp_dir: str, all_samples: bool = True) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    if not os.path.exists(SUBSET_ZIP_PATH):
        raise FileNotFoundError(f"CUBITAL subset archive not found at {SUBSET_ZIP_PATH}")

    with zipfile.ZipFile(SUBSET_ZIP_PATH, "r") as zf:
        for member in zf.namelist():
            if "__MACOSX" in member or os.path.basename(member).startswith("._"):
                continue
            zf.extract(member, tmp_dir)

    csv_path, root_dir = None, None
    for dirpath, _, filenames in os.walk(tmp_dir):
        if "dataset.csv" in filenames:
            csv_path = os.path.join(dirpath, "dataset.csv")
            root_dir = dirpath
            break
    if not csv_path:
        raise FileNotFoundError("dataset.csv not found inside CUBITAL/images/subset.zip")

    df = pd.read_csv(csv_path, index_col=[0])
    if not all_samples:
        n_train = int(len(df) * 0.70)
        n_val = int(len(df) * 0.20)
        df = df.iloc[n_train + n_val :]

    pairs = []
    for _, row in df.iterrows():
        img_rel = str(row["preprocessed_image"]).lstrip("/")
        mask_rel = str(row["mask"]).lstrip("/")
        img_path = os.path.join(root_dir, img_rel)
        mask_path = os.path.join(root_dir, mask_rel)
        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            continue
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        norm_img = preprocess_for_cubital(img, apply_clahe=False)
        gt_vein = preprocess_binary_mask(mask, vein_pixel_value=2)
        pairs.append((os.path.basename(img_rel), norm_img, gt_vein))
    return pairs


def load_external_dataset_pairs(
    dataset_dir: str, images_subdir: str, masks_subdir: str
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    img_dir = os.path.join(dataset_dir, images_subdir)
    mask_dir = os.path.join(dataset_dir, masks_subdir)
    if not os.path.isdir(img_dir) or not os.path.isdir(mask_dir):
        raise FileNotFoundError(f"Expected '{images_subdir}' and '{masks_subdir}' inside {dataset_dir}")

    mask_map = {
        os.path.splitext(f)[0]: os.path.join(mask_dir, f)
        for f in os.listdir(mask_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif"))
    }

    pairs = []
    for fname in sorted(os.listdir(img_dir)):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif")):
            continue
        mask_path = mask_map.get(os.path.splitext(fname)[0])
        if not mask_path:
            continue
        img = cv2.imread(os.path.join(img_dir, fname), cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        unique_vals = set(np.unique(mask).tolist())
        vein_val = 2 if unique_vals.issubset({0, 1, 2}) and 2 in unique_vals else None
        norm_img = preprocess_for_cubital(img, apply_clahe=True)
        gt_vein = preprocess_binary_mask(mask, vein_pixel_value=vein_val)
        pairs.append((fname, norm_img, gt_vein))
    return pairs


def evaluate(args: argparse.Namespace) -> None:
    print(f"Loading CUBITAL model from: {args.model_path}")
    model = tf.saved_model.load(args.model_path)
    infer_fn = model.signatures["serving_default"]

    if args.dataset_dir:
        mode_name = f"External Independent Dataset ({args.dataset_dir})"
        pairs = load_external_dataset_pairs(args.dataset_dir, args.images_subdir, args.masks_subdir)
    else:
        mode_name = "CUBITAL subset.zip (All 10 Unseen Pretrained Benchmark Samples)"
        with tempfile.TemporaryDirectory() as tmp_dir:
            pairs = load_cubital_subset_pairs(tmp_dir, all_samples=not args.split_only)

    if not pairs:
        raise RuntimeError("No valid image-mask pairs found for evaluation.")

    per_image = []
    for name, norm_img, gt_vein in pairs:
        batch = tf.convert_to_tensor(norm_img[np.newaxis, ..., np.newaxis], dtype=tf.float32)
        probs = np.clip(infer_fn(keras_tensor=batch)["output_0"].numpy()[0], 0.0, 1.0)
        pred_argmax = (np.argmax(probs, axis=-1) == 2).astype(np.uint8)
        pred_hyst = hysteresis_predict(probs[:, :, 2], hi=args.hi, lo=args.lo)

        m_arg = compute_binary_metrics(pred_argmax, gt_vein)
        m_hys = compute_binary_metrics(pred_hyst, gt_vein)
        per_image.append({
            "image": name,
            "argmax": {k: round(v, 4) for k, v in m_arg.items()},
            "hysteresis": {k: round(v, 4) for k, v in m_hys.items()},
        })

    def _agg(key: str) -> Dict[str, float]:
        return {
            "dice_mean": round(float(np.mean([x[key]["dice"] for x in per_image])), 4),
            "iou_mean": round(float(np.mean([x[key]["iou"] for x in per_image])), 4),
            "precision_mean": round(float(np.mean([x[key]["precision"] for x in per_image])), 4),
            "recall_mean": round(float(np.mean([x[key]["recall"] for x in per_image])), 4),
            "sensitivity_mean": round(float(np.mean([x[key]["sensitivity"] for x in per_image])), 4),
            "false_positive_rate_mean": round(float(np.mean([x[key]["false_positive_rate"] for x in per_image])), 4),
        }

    summary = {
        "evaluation_target": mode_name,
        "num_test_images": len(per_image),
        "argmax_metrics": _agg("argmax"),
        "hysteresis_metrics": _agg("hysteresis"),
        "hysteresis_thresholds": {"hi": args.hi, "lo": args.lo},
    }

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2))

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_image": per_image}, f, indent=2)
        print(f"\nSaved detailed metrics to {args.output_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CUBITAL U-Net vein segmentation.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Path to CUBITAL SavedModel")
    parser.add_argument("--dataset-dir", default=None, help="Path to external dataset (e.g., D:/udavis)")
    parser.add_argument("--images-subdir", default="images", help="Subfolder for NIR images")
    parser.add_argument("--masks-subdir", default="masks", help="Subfolder for vein masks")
    parser.add_argument("--split-only", action="store_true", help="Use only last 10% of subset.zip")
    parser.add_argument("--hi", type=float, default=0.35, help="Hysteresis high probability threshold")
    parser.add_argument("--lo", type=float, default=0.18, help="Hysteresis low probability threshold")
    parser.add_argument("--output-json", default="evaluation_results.json", help="Output JSON path")
    evaluate(parser.parse_args())
