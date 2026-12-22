"""
Train local RGB Vein Segmentation U-Net on D:\\rgb_vein_dataset\\armvein_export
Saves checkpoint to D:\\veinvision_models\\rgb_vein_unet.keras
Evaluates Dice, IoU, Precision, Recall, Sensitivity, and FPR on the unseen test/ split.
"""

import json
import os
from typing import List, Tuple

import cv2
import numpy as np
import tensorflow as tf

DATA_DIR = r"D:\rgb_vein_dataset\armvein_export"
OUT_DIR = r"D:\veinvision_models"
CKPT_PATH = os.path.join(OUT_DIR, "rgb_vein_unet.keras")
METRICS_PATH = os.path.join(OUT_DIR, "rgb_eval_metrics.json")

IMG_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 18


def load_pairs(split: str) -> Tuple[np.ndarray, np.ndarray]:
    sdir = os.path.join(DATA_DIR, split)
    jpgs = sorted([f for f in os.listdir(sdir) if f.lower().endswith(".jpg")])
    xs, ys = [], []
    for fname in jpgs:
        stem = os.path.splitext(fname)[0]
        mask_path = os.path.join(sdir, f"{stem}_mask.png")
        if not os.path.exists(mask_path):
            continue
        img = cv2.imread(os.path.join(sdir, fname), cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        img_rgb = cv2.cvtColor(cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        mask_r = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        vein_gt = (mask_r == 2).astype(np.float32)[..., np.newaxis]
        xs.append(img_rgb.astype(np.float32) / 255.0)
        ys.append(vein_gt)
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3)) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=input_shape)

    def conv_block(x, filters):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        return x

    c1 = conv_block(inputs, 24)
    p1 = tf.keras.layers.MaxPooling2D(2)(c1)

    c2 = conv_block(p1, 48)
    p2 = tf.keras.layers.MaxPooling2D(2)(c2)

    c3 = conv_block(p2, 96)
    p3 = tf.keras.layers.MaxPooling2D(2)(c3)

    c4 = conv_block(p3, 192)
    p4 = tf.keras.layers.MaxPooling2D(2)(c4)

    bn = conv_block(p4, 256)

    u4 = tf.keras.layers.UpSampling2D(2)(bn)
    u4 = tf.keras.layers.Concatenate()([u4, c4])
    d4 = conv_block(u4, 192)

    u3 = tf.keras.layers.UpSampling2D(2)(d4)
    u3 = tf.keras.layers.Concatenate()([u3, c3])
    d3 = conv_block(u3, 96)

    u2 = tf.keras.layers.UpSampling2D(2)(d3)
    u2 = tf.keras.layers.Concatenate()([u2, c2])
    d2 = conv_block(u2, 48)

    u1 = tf.keras.layers.UpSampling2D(2)(d2)
    u1 = tf.keras.layers.Concatenate()([u1, c1])
    d1 = conv_block(u1, 24)

    outputs = tf.keras.layers.Conv2D(1, 1, activation="sigmoid")(d1)
    return tf.keras.Model(inputs, outputs, name="rgb_vein_unet")


def dice_bce_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    smooth = 1e-6
    inter = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    union = tf.reduce_sum(y_true, axis=[1, 2, 3]) + tf.reduce_sum(y_pred, axis=[1, 2, 3])
    dice = (2.0 * inter + smooth) / (union + smooth)
    return tf.reduce_mean(bce) + tf.reduce_mean(1.0 - dice)


def augment(x, y):
    if tf.random.uniform(()) > 0.5:
        x = tf.image.flip_left_right(x)
        y = tf.image.flip_left_right(y)
    # Color/skin-tone & lighting jitter so model generalizes to RGB webcam/photos
    x = tf.image.random_brightness(x, 0.12)
    x = tf.image.random_contrast(x, 0.85, 1.25)
    # Random warm skin-tone tint
    tint = tf.random.uniform([1, 1, 3], minval=0.85, maxval=1.15)
    x = tf.clip_by_value(x * tint, 0.0, 1.0)
    return x, y


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading train / valid / test splits...")
    x_train, y_train = load_pairs("train")
    x_val, y_val = load_pairs("valid")
    x_test, y_test = load_pairs("test")
    print(f"Loaded -> train: {len(x_train)}, valid: {len(x_val)}, test: {len(x_test)}")

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(len(x_train))
        .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(BATCH_SIZE)

    model = build_unet()
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-4), loss=dice_bce_loss)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(CKPT_PATH, monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=2)
    model.save(CKPT_PATH)

    # Evaluate on unseen test split
    preds = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    dices, ious, precs, recs, fprs = [], [], [], [], []
    for p, g in zip(preds, y_test):
        pred_b = p[..., 0] >= 0.45
        gt_b = g[..., 0] >= 0.5
        tp = float(np.logical_and(pred_b, gt_b).sum())
        fp = float(np.logical_and(pred_b, ~gt_b).sum())
        fn = float(np.logical_and(~pred_b, gt_b).sum())
        tn = float(np.logical_and(~pred_b, ~gt_b).sum())
        dices.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0)
        ious.append(tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0)
        precs.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        recs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        fprs.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)

    metrics = {
        "dataset": "pavithra-m-jgvwz/armvein-4eleb/1 (png-mask-semantic)",
        "train_images": int(len(x_train)),
        "valid_images": int(len(x_val)),
        "test_images": int(len(x_test)),
        "epochs_trained": len(history.history["loss"]),
        "best_val_loss": round(float(min(history.history["val_loss"])), 4),
        "test_dice_mean": round(float(np.mean(dices)), 4),
        "test_iou_mean": round(float(np.mean(ious)), 4),
        "test_precision_mean": round(float(np.mean(precs)), 4),
        "test_recall_mean": round(float(np.mean(recs)), 4),
        "test_sensitivity_mean": round(float(np.mean(recs)), 4),
        "test_fpr_mean": round(float(np.mean(fprs)), 4),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("\n=== Test Split Evaluation ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
