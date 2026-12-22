"""
Isolated Vein Segmentation Evaluation Script (Read-Only on CUBITAL).
Computes Dice, IoU, Precision, and Recall for CUBITAL's pretrained U-Net
on either:
  1) CUBITAL's held-out test split (from CUBITAL/images/subset.zip, last 10%), OR
  2) An independent external binary-mask dataset (e.g., U-DAVIS once obtained).

Does NOT modify CUBITAL/ or mix any test images into training.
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
    """Center-crop to square, optionally apply CLAHE, resize to 512x512, and normalize to [-1, 1]."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    h, w = gray.shape
    if w > h:
        x0 = (w - h) // 2
        gray = gray[:, x0 : x0 + h]
    elif h > w:
        y0 = (h - w) // 2
        gray = gray[y0 : y0 + w, :]
    resized = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 127.5) - 1.0


def preprocess_binary_mask(mask_img: np.ndarray, vein_pixel_value: int = None) -> np.ndarray:
    """Center-crop to square and resize ground-truth mask with nearest-neighbor interpolation."""
    if mask_img.ndim == 3:
        mask_img = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
    h, w = mask_img.shape
    if w > h:
        x0 = (w - h) // 2
        mask_img = mask_img[:, x0 : x0 + h]
    elif h > w:
        y0 = (h - w) // 2
        mask_img = mask_img[y0 : y0 + w, :]
    resized = cv2.resize(mask_img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
    if vein_pixel_value is not None:
        return (resized == vein_pixel_value).astype(np.uint8)
    # Binary mask convention (> 0 or > 127)
    return (resized > 0).astype(np.uint8)


def compute_binary_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Compute Dice, IoU, Precision, and Recall for binary masks."""
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)

    tp = float(np.logical_and(pred_b, gt_b).sum())
    fp = float(np.logical_and(pred_b, ~gt_b).sum())
    fn = float(np.logical_and(~pred_b, gt_b).sum())

    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
    }


def load_cubital_test_pairs(tmp_dir: str) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Extract CUBITAL/images/subset.zip into a temp dir and return ONLY the 10% held-out test split."""
    if not os.path.exists(SUBSET_ZIP_PATH):
        raise FileNotFoundError(f"CUBITAL subset archive not found at {SUBSET_ZIP_PATH}")

    with zipfile.ZipFile(SUBSET_ZIP_PATH, "r") as zf:
        for member in zf.namelist():
            if "__MACOSX" in member or os.path.basename(member).startswith("._"):
                continue
            zf.extract(member, tmp_dir)

    # Locate dataset.csv inside extracted tree
    csv_path = None
    root_dir = None
    for dirpath, _, filenames in os.walk(tmp_dir):
        if "dataset.csv" in filenames:
            csv_path = os.path.join(dirpath, "dataset.csv")
            root_dir = dirpath
            break
    if not csv_path:
        raise FileNotFoundError("dataset.csv not found inside CUBITAL/images/subset.zip")

    df = pd.read_csv(csv_path, index_col=[0])
    total = len(df)
    n_train = int(total * 0.70)
    n_val = int(total * 0.20)
    test_df = df.iloc[n_train + n_val :]

    pairs = []
    for _, row in test_df.iterrows():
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
        # Preprocessed CUBITAL images already have CLAHE applied
        norm_img = preprocess_for_cubital(img, apply_clahe=False)
        gt_vein = preprocess_binary_mask(mask, vein_pixel_value=2)
        pairs.append((os.path.basename(img_rel), norm_img, gt_vein))
    return pairs


def load_external_dataset_pairs(
    dataset_dir: str, images_subdir: str, masks_subdir: str
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Load independent external dataset (e.g., U-DAVIS) matched by filename stem."""
    img_dir = os.path.join(dataset_dir, images_subdir)
    mask_dir = os.path.join(dataset_dir, masks_subdir)
    if not os.path.isdir(img_dir) or not os.path.isdir(mask_dir):
        raise FileNotFoundError(
            f"Expected '{images_subdir}' and '{masks_subdir}' folders inside {dataset_dir}"
        )

    mask_map = {}
    for fname in os.listdir(mask_dir):
        if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif")):
            stem = os.path.splitext(fname)[0]
            mask_map[stem] = os.path.join(mask_dir, fname)

    pairs = []
    for fname in sorted(os.listdir(img_dir)):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif")):
            continue
        stem = os.path.splitext(fname)[0]
        mask_path = mask_map.get(stem)
        if not mask_path:
            continue
        img = cv2.imread(os.path.join(img_dir, fname), cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        norm_img = preprocess_for_cubital(img, apply_clahe=True)
        gt_vein = preprocess_binary_mask(mask, vein_pixel_value=None)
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
        mode_name = "CUBITAL Held-Out Test Split (10% of subset.zip)"
        with tempfile.TemporaryDirectory() as tmp_dir:
            pairs = load_cubital_test_pairs(tmp_dir)

    if not pairs:
        raise RuntimeError("No valid image-mask pairs found for evaluation.")

    print(f"Evaluating on {len(pairs)} test image(s) [{mode_name}]...")
    per_image = []
    for name, norm_img, gt_vein in pairs:
        batch = tf.convert_to_tensor(norm_img[np.newaxis, ..., np.newaxis], dtype=tf.float32)
        outputs = infer_fn(keras_tensor=batch)
        logits = outputs["output_0"].numpy()[0]
        pred_class = np.argmax(logits, axis=-1)
        # Map CUBITAL class 2 (vein) to binary 1
        pred_vein = (pred_class == 2).astype(np.uint8)
        m = compute_binary_metrics(pred_vein, gt_vein)
        m["image"] = name
        per_image.append(m)

    summary = {
        "evaluation_target": mode_name,
        "num_test_images": len(per_image),
        "dice_mean": round(float(np.mean([x["dice"] for x in per_image])), 4),
        "dice_std": round(float(np.std([x["dice"] for x in per_image])), 4),
        "iou_mean": round(float(np.mean([x["iou"] for x in per_image])), 4),
        "iou_std": round(float(np.std([x["iou"] for x in per_image])), 4),
        "precision_mean": round(float(np.mean([x["precision"] for x in per_image])), 4),
        "recall_mean": round(float(np.mean([x["recall"] for x in per_image])), 4),
    }

    print("\n=== Evaluation Results ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_image": per_image}, f, indent=2)
        print(f"\nSaved detailed metrics to {args.output_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CUBITAL U-Net vein segmentation.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Path to CUBITAL SavedModel")
    parser.add_argument("--dataset-dir", default=None, help="Path to external dataset (e.g., datasets/udavis)")
    parser.add_argument("--images-subdir", default="images", help="Subfolder for NIR images")
    parser.add_argument("--masks-subdir", default="masks", help="Subfolder for binary vein masks")
    parser.add_argument("--output-json", default="evaluation_results.json", help="Output JSON report path")
    evaluate(parser.parse_args())
