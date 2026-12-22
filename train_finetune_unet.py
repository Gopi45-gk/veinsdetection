"""
Standalone Subject-Level Fine-Tuning Script for CUBITAL U-Net (Outside frontend/ and backend/).
Requires the full CUBITAL NIR dataset (square_final_dataset512x512.zip or final_dataset.zip)
extracted to --data-dir (recommended on D:\\cubital_dataset due to C: disk limits).

Enforces strict subject-level train / val / test splitting via participant_id so no subject
appears in multiple splits, uses Dice + Binary Cross-Entropy loss for thin-vein continuity,
and evaluates Dice, IoU, Precision, Recall, Sensitivity, and FPR on the held-out test split.
"""

import argparse
import os
import random
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

IMAGE_SIZE = 512


def subject_level_split(
    df: pd.DataFrame,
    participant_col: str = "participant_id",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataframe strictly by participant ID to prevent subject leakage."""
    if participant_col not in df.columns:
        raise KeyError(f"Column '{participant_col}' not found in dataset.csv; cannot guarantee subject-level split.")
    pids = list(df[participant_col].dropna().unique())
    rng = random.Random(seed)
    rng.shuffle(pids)

    n = len(pids)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_pids = set(pids[:n_train])
    val_pids = set(pids[n_train : n_train + n_val])
    test_pids = set(pids[n_train + n_val :])

    return (
        df[df[participant_col].isin(train_pids)].reset_index(drop=True),
        df[df[participant_col].isin(val_pids)].reset_index(drop=True),
        df[df[participant_col].isin(test_pids)].reset_index(drop=True),
    )


def dice_bce_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    y_true = tf.cast(y_true, tf.float32)
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    smooth = 1e-6
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    union = tf.reduce_sum(y_true, axis=[1, 2, 3]) + tf.reduce_sum(y_pred, axis=[1, 2, 3])
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return bce + (1.0 - dice)


def build_dataset(df: pd.DataFrame, data_dir: str, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    img_paths = [os.path.join(data_dir, str(p).lstrip("/")) for p in df["preprocessed_image"].values]
    mask_paths = [os.path.join(data_dir, str(p).lstrip("/")) for p in df["mask"].values]

    def _load(img_p, mask_p):
        img = tf.io.read_file(img_p)
        img = tf.image.decode_png(img, channels=1)
        img = tf.image.resize(img, [IMAGE_SIZE, IMAGE_SIZE])
        img = (tf.cast(img, tf.float32) / 127.5) - 1.0

        m = tf.io.read_file(mask_p)
        m = tf.image.decode_png(m, channels=1)
        m = tf.image.resize(m, [IMAGE_SIZE, IMAGE_SIZE], method="nearest")
        vein_mask = tf.cast(tf.equal(m, 2), tf.float32)
        return img, vein_mask

    ds = tf.data.Dataset.from_tensor_slices((img_paths, mask_paths))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(img_paths), 1000))
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Subject-level fine-tuning for CUBITAL vein segmentation.")
    parser.add_argument("--data-dir", required=True, help="Extracted CUBITAL dataset folder containing dataset.csv")
    parser.add_argument("--base-keras", default=os.path.join("CUBITAL", "edgeai", "models", "unet.keras"))
    parser.add_argument("--output-dir", default="D:/veinvision_finetuned")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    csv_path = os.path.join(args.data_dir, "dataset.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"dataset.csv not found in {args.data_dir}")

    df = pd.read_csv(csv_path)
    train_df, val_df, test_df = subject_level_split(df)
    print(f"Subject-level split -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    train_ds = build_dataset(train_df, args.data_dir, args.batch_size, shuffle=True)
    val_ds = build_dataset(val_df, args.data_dir, args.batch_size, shuffle=False)
    test_ds = build_dataset(test_df, args.data_dir, args.batch_size, shuffle=False)

    model = tf.keras.models.load_model(args.base_keras, compile=False)
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss=dice_bce_loss, metrics=["accuracy"])

    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_path = os.path.join(args.output_dir, "best_vein_unet.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # Evaluate on held-out unseen subject test set
    dices, ious, precs, recs, fprs = [], [], [], [], []
    for x_batch, y_batch in test_ds:
        preds = model.predict(x_batch, verbose=0)
        for p, g in zip(preds, y_batch.numpy()):
            pred_b = p[..., 0] >= 0.45
            gt_b = g[..., 0] >= 0.5
            tp = float(np.logical_and(pred_b, gt_b).sum())
            fp = float(np.logical_and(pred_b, ~gt_b).sum())
            fn = float(np.logical_and(~pred_b, gt_b).sum())
            tn = float(np.logical_and(~pred_b, ~gt_b).sum())
            dices.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0)
            ious.append(tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0)
            precs.append(tp / (tp + fp) if (tp + fp) > 0 else 0)
            recs.append(tp / (tp + fn) if (tp + fn) > 0 else 0)
            fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0)

    print("\n=== Held-Out Subject Test Metrics ===")
    print(f"Dice: {np.mean(dices):.4f} | IoU: {np.mean(ious):.4f} | Precision: {np.mean(precs):.4f} | Recall/Sens: {np.mean(recs):.4f} | FPR: {np.mean(fprs):.4f}")


if __name__ == "__main__":
    main()
