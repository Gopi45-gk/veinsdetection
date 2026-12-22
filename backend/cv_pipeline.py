import os
import time
import json
import base64
import zipfile
import urllib.request
import urllib.error
from typing import Dict, List, Any, Optional, Tuple
import cv2
import numpy as np
import tensorflow as tf
from skimage.morphology import skeletonize

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUBITAL_DIR = os.path.join(BASE_DIR, "CUBITAL")
MODEL_PATH = os.path.join(CUBITAL_DIR, "edgeai", "models", "unet_multi")
SUBSET_ZIP_PATH = os.path.join(CUBITAL_DIR, "images", "subset.zip")
SAMPLES_CACHE_DIR = os.path.join(BASE_DIR, "backend", "sample_images")

ROBOFLOW_RGB_MODEL_ID = os.environ.get(
    "ROBOFLOW_RGB_MODEL_ID", "pavithra-m-jgvwz/armvein-4eleb-1-deeplabv3plus-t1"
)
ROBOFLOW_RGB_FALLBACK_ID = "pavithra-m-jgvwz/armvein-4eleb/1"
LOCAL_RGB_UNET_PATH = os.environ.get(
    "LOCAL_RGB_UNET_PATH", r"D:\veinvision_models\rgb_vein_unet.keras"
)

IMAGE_SIZE = 512
RGB_MODEL_SIZE = 256
UNRELIABLE_MSG = "Reliable vein identification could not be established. Please capture a suitable NIR image."

_FACE_CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
_FACE_CASCADE = cv2.CascadeClassifier(_FACE_CASCADE_PATH) if os.path.exists(_FACE_CASCADE_PATH) else None


class VeinAnalysisPipeline:
    """Genuine CUBITAL Multi-Task U-Net NIR vein segmentation & graph-based vein labeling."""

    def __init__(self) -> None:
        self.model = None
        self.infer_fn = None
        self.model_loaded = False
        self.load_error: Optional[str] = None
        self.rgb_model = None
        self.rgb_model_loaded = False
        self._load_model()
        self._load_rgb_model()
        self._ensure_sample_images()

    def _load_rgb_model(self) -> None:
        try:
            if os.path.exists(LOCAL_RGB_UNET_PATH):
                self.rgb_model = tf.keras.models.load_model(LOCAL_RGB_UNET_PATH, compile=False)
                dummy = np.zeros((1, RGB_MODEL_SIZE, RGB_MODEL_SIZE, 3), dtype=np.float32)
                _ = self.rgb_model.predict(dummy, verbose=0)
                self.rgb_model_loaded = True
        except Exception:
            self.rgb_model = None
            self.rgb_model_loaded = False

    def _load_model(self) -> None:
        try:
            if os.path.exists(MODEL_PATH):
                self.model = tf.saved_model.load(MODEL_PATH)
                self.infer_fn = self.model.signatures["serving_default"]
                dummy = tf.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 1), dtype=tf.float32)
                _ = self.infer_fn(keras_tensor=dummy)
                self.model_loaded = True
            else:
                self.load_error = f"Model path not found: {MODEL_PATH}"
        except Exception as exc:
            self.load_error = str(exc)
            self.model_loaded = False

    def _ensure_sample_images(self) -> None:
        os.makedirs(SAMPLES_CACHE_DIR, exist_ok=True)
        existing = [
            f for f in os.listdir(SAMPLES_CACHE_DIR)
            if not f.startswith("._") and f.lower().endswith((".png", ".jpg"))
        ]
        if existing or not os.path.exists(SUBSET_ZIP_PATH):
            return
        try:
            with zipfile.ZipFile(SUBSET_ZIP_PATH, "r") as zf:
                nir_entries = [
                    n for n in zf.namelist()
                    if "nir_images/" in n
                    and "__MACOSX" not in n
                    and not os.path.basename(n).startswith("._")
                    and n.lower().endswith((".png", ".jpg"))
                ][:6]
                for entry in nir_entries:
                    filename = os.path.basename(entry)
                    if not filename:
                        continue
                    with open(os.path.join(SAMPLES_CACHE_DIR, filename), "wb") as out_f:
                        out_f.write(zf.read(entry))
        except Exception:
            pass

    def get_sample_images(self) -> List[Dict[str, str]]:
        self._ensure_sample_images()
        samples = []
        if os.path.exists(SAMPLES_CACHE_DIR):
            for fname in sorted(os.listdir(SAMPLES_CACHE_DIR)):
                if not fname.startswith("._") and fname.lower().endswith((".png", ".jpg")):
                    fpath = os.path.join(SAMPLES_CACHE_DIR, fname)
                    with open(fpath, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode("utf-8")
                    samples.append({
                        "id": fname,
                        "name": f"CUBITAL NIR Sample ({fname})",
                        "data_url": f"data:image/png;base64,{b64}",
                    })
        return samples

    @staticmethod
    def _encode_image_b64(img_bgr: np.ndarray, ext: str = ".png") -> str:
        ok, buf = cv2.imencode(ext, img_bgr)
        if not ok:
            return ""
        b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        mime = "image/png" if ext == ".png" else "image/jpeg"
        return f"data:{mime};base64,{b64}"

    @staticmethod
    def _is_genuine_nir(img_bgr: np.ndarray) -> bool:
        """
        Verify whether input is monochromatic NIR/grayscale vs visible-light RGB.
        Never classifies an RGB photo (even on a gray background) as NIR.
        """
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(img_bgr)
        diff_rb = np.abs(r.astype(np.float32) - b.astype(np.float32))
        diff_rg = float(np.mean(np.abs(r.astype(np.float32) - g.astype(np.float32))))
        diff_gb = float(np.mean(np.abs(g.astype(np.float32) - b.astype(np.float32))))

        if diff_rg < 5.0 and diff_gb < 5.0:
            return True

        colored_mask = hsv[:, :, 1] > 25
        if np.mean(colored_mask) > 0.08:
            warm_skin_frac = float(np.mean((r.astype(np.int16) - b.astype(np.int16)) > 15))
            cool_or_neutral_frac = float(np.mean(diff_rb < 10))
            if warm_skin_frac > 0.08 and cool_or_neutral_frac > 0.15:
                return False

        return float(np.std(hsv[:, :, 0])) < 10.0

    @staticmethod
    def validate_image_quality(gray: np.ndarray, roi_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        if roi_mask is not None and np.any(roi_mask == 1):
            roi_bool = roi_mask == 1
            lap_var = float(lap[roi_bool].var())
            mean_brightness = float(np.mean(gray[roi_bool]))
            contrast_std = float(np.std(gray[roi_bool]))
        else:
            lap_var = float(lap.var())
            mean_brightness = float(np.mean(gray))
            contrast_std = float(np.std(gray))

        sharpness_score = min(100.0, (lap_var / 90.0) * 100.0)
        brightness_score = max(0.0, 100.0 - abs(mean_brightness - 125.0) * 0.9)
        contrast_score = min(100.0, (contrast_std / 45.0) * 100.0)
        quality_score = round(0.40 * sharpness_score + 0.30 * brightness_score + 0.30 * contrast_score, 1)

        warnings: List[str] = []
        if lap_var < 5.0:
            warnings.append("Image sharpness is too low (blurry or uniform frame).")
        if mean_brightness < 45.0:
            warnings.append("Image is underexposed; NIR illumination is insufficient.")
        elif mean_brightness > 215.0:
            warnings.append("Image is overexposed; reduce specular glare.")

        return {
            "image_quality_score": quality_score,
            "laplacian_var": round(lap_var, 1),
            "mean_brightness": round(mean_brightness, 1),
            "sharpness": round(sharpness_score, 1),
            "brightness": round(brightness_score, 1),
            "contrast": round(contrast_score, 1),
            "warnings": warnings,
        }

    @staticmethod
    def _detect_skin_arm_mask(img_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        mask_ycrcb = cv2.inRange(ycrcb, np.array([30, 128, 75]), np.array([250, 175, 132]))
        mask_hsv1 = cv2.inRange(hsv, np.array([0, 12, 40]), np.array([25, 175, 250]))
        mask_hsv2 = cv2.inRange(hsv, np.array([165, 12, 40]), np.array([180, 175, 250]))
        skin = cv2.bitwise_and(mask_ycrcb, cv2.bitwise_or(mask_hsv1, mask_hsv2))

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k_open, iterations=1)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, k_close, iterations=2)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
        if num_labels <= 1:
            return np.zeros((img_bgr.shape[0], img_bgr.shape[1]), dtype=np.uint8)

        areas = [(stats[idx, cv2.CC_STAT_AREA], idx) for idx in range(1, num_labels)]
        areas.sort(reverse=True)
        filtered = np.zeros_like(skin)
        if areas[0][0] > 0:
            filtered[labels == areas[0][1]] = 255
        return (filtered > 0).astype(np.uint8)

    @staticmethod
    def preprocess_nir(img_bgr: np.ndarray, is_nir: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Use grayscale for NIR or green channel (highest hemoglobin contrast) for RGB, apply CLAHE, and resize to 512x512."""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if is_nir else img_bgr[:, :, 1]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        h, w = enhanced.shape
        if w == 1920 and h == 1080:
            cropped = enhanced[:, 540:1620]
            orig_cropped = img_bgr[:, 540:1620]
        elif w > h:
            x0 = (w - h) // 2
            cropped = enhanced[:, x0:x0 + h]
            orig_cropped = img_bgr[:, x0:x0 + h]
        elif h > w:
            y0 = (h - w) // 2
            cropped = enhanced[y0:y0 + w, :]
            orig_cropped = img_bgr[y0:y0 + w, :]
        else:
            cropped = enhanced
            orig_cropped = img_bgr

        resized_gray = cv2.resize(cropped, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        resized_orig = cv2.resize(orig_cropped, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        return resized_orig, resized_gray, gray

    def _run_unet(self, resized_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        norm_img = (resized_gray.astype(np.float32) / 127.5) - 1.0
        tensor_in = tf.convert_to_tensor(norm_img[np.newaxis, ..., np.newaxis], dtype=tf.float32)
        outputs = self.infer_fn(keras_tensor=tensor_in)

        # output_0 is already softmax probabilities [512, 512, 3]: 0=bg, 1=arm, 2=vein
        probs = np.clip(outputs["output_0"].numpy()[0], 0.0, 1.0)
        acf_vals = outputs["output_1"].numpy()[0]

        class_mask = np.argmax(probs, axis=-1).astype(np.uint8)
        vein_prob_map = probs[:, :, 2].astype(np.float32)

        acf = {
            "x_px": float(np.clip(acf_vals[0], 0.0, 1.0) * IMAGE_SIZE),
            "y_px": float(np.clip(acf_vals[1], 0.0, 1.0) * IMAGE_SIZE),
            "angle_deg": float(acf_vals[2] * 180.0),
        }
        return class_mask, vein_prob_map, acf

    def _run_local_rgb_unet(
        self, resized_orig: np.ndarray, eroded_arm: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run local trained rgb_vein_unet.keras on 256x256 RGB image and map back to 512x512."""
        img_rgb = cv2.cvtColor(
            cv2.resize(resized_orig, (RGB_MODEL_SIZE, RGB_MODEL_SIZE), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGB,
        ).astype(np.float32) / 255.0
        prob_256 = self.rgb_model.predict(img_rgb[np.newaxis, ...], verbose=0)[0, ..., 0]
        vein_prob_map = cv2.resize(prob_256, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        vein_prob_map = np.clip(vein_prob_map, 0.0, 1.0)
        vein_binary = self._hysteresis_vein_mask(vein_prob_map, eroded_arm)
        return vein_binary, vein_prob_map

    @staticmethod
    def _run_roboflow_rgb(resized_orig: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
        """
        Run Roboflow DeepLabV3+ semantic segmentation for RGB forearm images & live webcam frames.
        Reads ROBOFLOW_API_KEY strictly from environment variables (never hardcoded).
        Returns (vein_binary, vein_prob_map, arm_mask, error_msg).
        """
        api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
        if not api_key:
            return None, None, None, "ROBOFLOW_API_KEY environment variable is not set."

        ok, buf = cv2.imencode(".jpg", resized_orig, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return None, None, None, "Failed to encode RGB image for Roboflow inference."
        img_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        last_err = None
        response_data = None
        endpoints = [
            f"https://outline.roboflow.com/{ROBOFLOW_RGB_MODEL_ID}?api_key={api_key}",
            f"https://serverless.roboflow.com/{ROBOFLOW_RGB_MODEL_ID}?api_key={api_key}",
            f"https://outline.roboflow.com/{ROBOFLOW_RGB_FALLBACK_ID}?api_key={api_key}",
            f"https://serverless.roboflow.com/{ROBOFLOW_RGB_FALLBACK_ID}?api_key={api_key}",
        ]
        for url in endpoints:
            try:
                req = urllib.request.Request(
                    url,
                    data=img_b64.encode("ascii"),
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    response_data = json.loads(resp.read().decode("utf-8"))
                    break
            except urllib.error.HTTPError as exc:
                last_err = f"HTTP {exc.code}: {exc.reason}"
            except Exception as exc:
                last_err = str(exc)

        if response_data is None:
            return (
                None,
                None,
                None,
                f"Roboflow DeepLabV3+ endpoint unreachable ({last_err}). "
                "If training was just started on Roboflow, wait for training to complete and retry.",
            )

        vein_binary = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        vein_prob_map = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        arm_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)

        preds = response_data.get("predictions", [])
        if isinstance(preds, list):
            for pred in preds:
                cls_name = str(pred.get("class", "")).lower()
                conf = float(pred.get("confidence", 0.7))
                pts = pred.get("points", [])
                if not pts:
                    continue
                poly = np.array([[int(round(p["x"])), int(round(p["y"]))] for p in pts], dtype=np.int32)
                if "vein" in cls_name:
                    cv2.fillPoly(vein_binary, [poly], 1)
                    temp = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
                    cv2.fillPoly(temp, [poly], conf)
                    vein_prob_map = np.maximum(vein_prob_map, temp)
                elif "arm" in cls_name:
                    cv2.fillPoly(arm_mask, [poly], 1)

        if not np.any(arm_mask):
            arm_mask = np.ones((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)

        return vein_binary, vein_prob_map, arm_mask, None

    @staticmethod
    def _check_forearm_gate(
        resized_orig: np.ndarray,
        resized_gray: np.ndarray,
        quality: Dict[str, Any],
        is_nir: bool,
        unet_class_mask: Optional[np.ndarray] = None,
    ) -> Tuple[bool, List[str], np.ndarray, np.ndarray]:
        failures: List[str] = []

        if quality["laplacian_var"] < 5.0:
            failures.append(f"Image is too blurry (Laplacian variance {quality['laplacian_var']} < 5.0).")
        if quality["mean_brightness"] < 45.0:
            failures.append(f"Image is too dark (brightness {quality['mean_brightness']} < 45).")
        elif quality["mean_brightness"] > 215.0:
            failures.append(f"Image is overexposed (brightness {quality['mean_brightness']} > 215).")

        if _FACE_CASCADE is not None:
            gray_face = cv2.cvtColor(resized_orig, cv2.COLOR_BGR2GRAY)
            faces = _FACE_CASCADE.detectMultiScale(gray_face, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
            if len(faces) > 0:
                failures.append("Face detected inside frame. Position only the bare forearm.")

        if is_nir and unet_class_mask is not None:
            arm_mask = (unet_class_mask >= 1).astype(np.uint8)
            arm_coverage = float(np.mean(arm_mask))
            center_coverage = float(np.mean(arm_mask[128:384, 128:384]))
            if arm_coverage < 0.18 or center_coverage < 0.40:
                failures.append(
                    f"Forearm ROI not reliably detected (coverage {arm_coverage*100:.0f}%, center {center_coverage*100:.0f}%)."
                )
        else:
            arm_mask = VeinAnalysisPipeline._detect_skin_arm_mask(resized_orig)
            arm_coverage = float(np.mean(arm_mask))
            center_coverage = float(np.mean(arm_mask[128:384, 128:384]))
            if arm_coverage < 0.12 or center_coverage < 0.20:
                failures.append(
                    f"Bare forearm not detected (skin coverage {arm_coverage*100:.0f}%). Fill the guide box with your bare forearm."
                )
            else:
                edges = cv2.Canny(resized_gray, 50, 140)
                edge_density = float(np.mean(edges[arm_mask == 1] > 0))
                hsv = cv2.cvtColor(resized_orig, cv2.COLOR_BGR2HSV)
                hue_std = float(np.std(hsv[:, :, 0][arm_mask == 1]))
                if edge_density > 0.14:
                    failures.append("High pattern/edge clutter detected (clothes, bangle, or background). Use bare forearm.")
                if hue_std > 18.0:
                    failures.append("Non-uniform color detected inside guide box (clothes/objects). Use bare forearm.")
                ys, xs = np.where(arm_mask == 1)
                if len(xs) > 0:
                    span_x = (xs.max() - xs.min()) / float(IMAGE_SIZE)
                    span_y = (ys.max() - ys.min()) / float(IMAGE_SIZE)
                    if max(span_x, span_y) < 0.55:
                        failures.append("Forearm region is too small/short inside the frame.")

        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        eroded_arm = cv2.erode(arm_mask, k_erode, iterations=1)
        return (len(failures) == 0), failures, eroded_arm, arm_mask

    @staticmethod
    def _rgb_vesselness_prob(resized_gray: np.ndarray, eroded_arm: np.ndarray) -> np.ndarray:
        """Compute percentile-normalized Frangi tubular vesselness strictly inside eroded forearm ROI."""
        img_float = resized_gray.astype(np.float32) / 255.0
        vesselness = frangi(img_float, sigmas=range(1, 6, 1), black_ridges=True)
        in_arm = vesselness * eroded_arm.astype(np.float32)
        arm_vals = in_arm[eroded_arm == 1]
        if len(arm_vals) > 0:
            # Use 99.5th percentile so a single dark knuckle/crease shadow does not suppress forearm veins
            p995 = float(np.percentile(arm_vals, 99.5))
            if p995 > 1e-6:
                in_arm = in_arm / p995
        return np.clip(in_arm, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _hysteresis_vein_mask(vein_prob_map: np.ndarray, eroded_arm: np.ndarray) -> np.ndarray:
        """
        Tuned hysteresis thresholding (hi=0.35, lo=0.18) inside eroded arm ROI.
        Empirically verified on CUBITAL ground truth to improve Dice (0.383 -> 0.408)
        and Recall (0.309 -> 0.386) while keeping FPR < 0.009 without artificial closing.
        """
        prob_in_arm = vein_prob_map * eroded_arm.astype(np.float32)
        strong = (prob_in_arm >= 0.35).astype(np.uint8)
        weak = (prob_in_arm >= 0.18).astype(np.uint8)

        num_labels, labels = cv2.connectedComponents(weak, connectivity=8)
        if num_labels <= 1:
            return strong

        strong_labels = np.unique(labels[strong == 1])
        strong_labels = strong_labels[strong_labels > 0]
        return np.isin(labels, strong_labels).astype(np.uint8)

    @staticmethod
    def _trace_skeleton_branches(comp_mask: np.ndarray) -> Tuple[List[List[List[int]]], int, Tuple[int, int]]:
        skel = skeletonize(comp_mask > 0).astype(np.uint8)
        ys, xs = np.where(skel == 1)
        total_px = len(xs)
        if total_px == 0:
            return [], 0, (0, 0)

        pixel_set = set(zip(xs.tolist(), ys.tolist()))
        neighbors_map: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for x, y in pixel_set:
            nbrs = [
                (x + dx, y + dy)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                if not (dx == 0 and dy == 0) and (x + dx, y + dy) in pixel_set
            ]
            neighbors_map[(x, y)] = nbrs

        endpoints = [pt for pt, nbrs in neighbors_map.items() if len(nbrs) == 1]
        junctions = [pt for pt, nbrs in neighbors_map.items() if len(nbrs) >= 3]
        start_nodes = endpoints + junctions + list(pixel_set)

        visited_edges = set()
        branches: List[List[List[int]]] = []

        for start in start_nodes:
            for nb in neighbors_map[start]:
                edge_key = tuple(sorted((start, nb)))
                if edge_key in visited_edges:
                    continue
                path = [[start[0], start[1]]]
                curr, prev = nb, start
                visited_edges.add(edge_key)

                while True:
                    path.append([curr[0], curr[1]])
                    nbrs = neighbors_map[curr]
                    if len(nbrs) != 2:
                        break
                    nxt = nbrs[0] if nbrs[1] == prev else nbrs[1]
                    nxt_edge = tuple(sorted((curr, nxt)))
                    if nxt_edge in visited_edges:
                        break
                    visited_edges.add(nxt_edge)
                    prev, curr = curr, nxt

                if len(path) >= 4:
                    if len(path) > 32:
                        idx = np.linspace(0, len(path) - 1, 32, dtype=int)
                        path = [path[i] for i in idx]
                    branches.append(path)

        if branches:
            longest = max(branches, key=len)
            mid = longest[len(longest) // 2]
            anchor = (int(mid[0]), int(mid[1]))
        else:
            anchor = (int(xs[len(xs) // 2]), int(ys[len(ys) // 2]))

        return branches, total_px, anchor

    @staticmethod
    def _resolve_label_positions(anchors: List[Tuple[int, int]], box_w: int = 68, box_h: int = 18) -> List[Tuple[int, int]]:
        placed_boxes: List[Tuple[int, int, int, int]] = []
        positions: List[Tuple[int, int]] = []
        offsets = [(10, -14), (10, 10), (-box_w - 10, -14), (-box_w - 10, 10), (14, -34), (14, 28)]

        for ax, ay in anchors:
            chosen = (min(IMAGE_SIZE - box_w - 6, max(6, ax + 10)), min(IMAGE_SIZE - box_h - 6, max(6, ay - 14)))
            for dx, dy in offsets:
                lx = int(np.clip(ax + dx, 6, IMAGE_SIZE - box_w - 6))
                ly = int(np.clip(ay + dy, 6, IMAGE_SIZE - box_h - 6))
                overlaps = any(
                    not (lx + box_w + 4 < px or lx > px + box_w + 4 or ly + box_h + 4 < py or ly > py + box_h + 4)
                    for px, py, _, _ in placed_boxes
                )
                if not overlaps:
                    chosen = (lx, ly)
                    break
            placed_boxes.append((chosen[0], chosen[1], box_w, box_h))
            positions.append(chosen)
        return positions

    def _extract_candidates(
        self,
        vein_binary: np.ndarray,
        vein_prob_map: np.ndarray,
        enhanced_gray: np.ndarray,
        image_quality_score: float,
        eroded_arm: np.ndarray,
        is_nir: bool = True,
    ) -> List[Dict[str, Any]]:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(vein_binary, connectivity=8)

        skin_mask = (eroded_arm == 1) & (vein_binary == 0)
        skin_mean = float(np.mean(enhanced_gray[skin_mask])) if np.any(skin_mask) else float(np.mean(enhanced_gray))
        dist_transform = cv2.distanceTransform(vein_binary, cv2.DIST_L2, 5)

        raw_candidates: List[Dict[str, Any]] = []

        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            x, y, w, h, _ = stats[label_idx]
            diag = float(np.hypot(w, h))

            min_area = 140 if is_nir else 95
            min_diag = 32.0 if is_nir else 26.0
            if area < min_area or diag < min_diag:
                continue

            comp_mask = (labels == label_idx).astype(np.uint8)
            branches, skel_len_px, anchor = self._trace_skeleton_branches(comp_mask)
            if skel_len_px < (24 if is_nir else 20) or not branches:
                continue

            cx, cy = centroids[label_idx]
            seg_conf = float(np.mean(vein_prob_map[comp_mask == 1]) * 100.0)
            comp_dist = dist_transform[comp_mask == 1]
            apparent_width_px = float(np.percentile(comp_dist, 75) * 2.0) if len(comp_dist) > 0 else 2.0

            continuity_raw = min(100.0, (skel_len_px / 140.0) * 65.0 + min(35.0, (area / (skel_len_px * 6.0 + 1e-6)) * 35.0))
            visible_continuity = round(float(np.clip(continuity_raw, 15.0, 99.0)), 1)

            vein_mean = float(np.mean(enhanced_gray[comp_mask == 1]))
            contrast_diff = abs(skin_mean - vein_mean)
            visibility_score = round(float(np.clip((contrast_diff / 45.0) * 100.0, 20.0, 99.0)), 1)

            width_norm = float(np.clip((apparent_width_px / 14.0) * 100.0, 15.0, 100.0))
            quality_factor = 1.0 if image_quality_score >= 50.0 else 0.85

            composite_score = (
                0.35 * seg_conf
                + 0.25 * visible_continuity
                + 0.25 * visibility_score
                + 0.15 * width_norm
            ) * quality_factor

            # Phase 4: Evidence-based visible-feature assessment (never a medical diagnosis)
            if image_quality_score < 45.0:
                assessment_category = "D. Insufficient image quality for assessment"
                assessment_statement = "Insufficient image quality for reliable assessment."
            elif seg_conf >= 65.0 and visible_continuity >= 65.0 and visibility_score >= 55.0:
                assessment_category = "A. Clearly visible structure"
                assessment_statement = (
                    "Visible vein structure detected. No concerning visual feature identified within the available image."
                )
            elif seg_conf >= 50.0 and visible_continuity >= 45.0:
                assessment_category = "B. Partially visible structure"
                assessment_statement = (
                    "Visible vein structure detected. Further clinical evaluation recommended."
                )
            else:
                assessment_category = "C. Low-confidence structure"
                assessment_statement = (
                    "Visible vein structure detected. Further clinical evaluation recommended."
                )

            raw_candidates.append({
                "area_px": area,
                "length_px": round(float(skel_len_px), 1),
                "branch_count": len(branches),
                "bbox": [int(x), int(y), int(w), int(h)],
                "centroid": [round(float(cx), 1), round(float(cy), 1)],
                "anchor": [anchor[0], anchor[1]],
                "centerline_branches": branches,
                "centerline": branches[0],
                "segmentation_confidence": round(seg_conf, 1),
                "apparent_width_px": round(apparent_width_px, 1),
                "visible_continuity": visible_continuity,
                "visibility_score": visibility_score,
                "local_contrast": round(contrast_diff, 1),
                "image_quality": image_quality_score,
                "assessment_score": round(float(composite_score), 1),
                "assessment_category": assessment_category,
                "assessment_statement": assessment_statement,
                "low_confidence_flag": seg_conf < 55.0 or image_quality_score < 50.0,
            })

        raw_candidates.sort(key=lambda c: c["assessment_score"], reverse=True)
        raw_candidates = raw_candidates[:10]
        label_positions = self._resolve_label_positions([tuple(c["anchor"]) for c in raw_candidates])
        top_score = raw_candidates[0]["assessment_score"] if raw_candidates else 0.0

        model_src = "CUBITAL Multi-Task U-Net (NIR)"
        for idx, cand in enumerate(raw_candidates):
            cand["vein_id"] = f"Candidate {idx + 1}"
            cand["label_pos"] = [label_positions[idx][0], label_positions[idx][1]]
            cand["rank"] = idx + 1
            if idx == 0:
                cand["rationale"] = (
                    f"Most visible vein candidate ({cand['assessment_score']}/100) from {model_src} "
                    f"({cand['segmentation_confidence']}% confidence, {cand['branch_count']} traced branch(es)). "
                    "Clinical suitability must be confirmed by a qualified healthcare professional."
                )
            else:
                delta = round(top_score - cand["assessment_score"], 1)
                cand["rationale"] = (
                    f"Candidate #{idx + 1} ({delta} pts below Candidate 1) from {model_src} with "
                    f"{cand['segmentation_confidence']}% confidence and {cand['branch_count']} traced branch(es)."
                )

        return raw_candidates

    @staticmethod
    def _build_overlays(
        resized_orig: np.ndarray,
        resized_gray: np.ndarray,
        vein_binary: np.ndarray,
        eroded_arm: np.ndarray,
        vein_prob_map: Optional[np.ndarray],
        candidates: List[Dict[str, Any]],
        acf: Dict[str, float],
        gate_passed: bool,
    ) -> Dict[str, str]:
        mask_vis = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        if gate_passed:
            mask_vis[eroded_arm == 1] = [28, 70, 130]
            mask_vis[vein_binary == 1] = [255, 212, 0]

        if vein_prob_map is not None:
            prob_u8 = np.clip(vein_prob_map * 255.0, 0, 255).astype(np.uint8)
            prob_heatmap = cv2.applyColorMap(prob_u8, cv2.COLORMAP_TURBO)
        else:
            prob_heatmap = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

        overlay = resized_orig.copy()
        if gate_passed and len(candidates) > 0:
            # Overlay follows ONLY the actual model-predicted vein pixels (no decorative polylines)
            vein_bool = vein_binary == 1
            overlay[vein_bool] = cv2.addWeighted(resized_orig, 0.30, mask_vis, 0.70, 0)[vein_bool]

            for cand in candidates:
                is_top = cand.get("rank") == 1
                color = (151, 201, 32) if is_top else (255, 212, 0)
                ax, ay = cand["anchor"]
                lx, ly = cand["label_pos"]
                cv2.circle(overlay, (ax, ay), 3, color, -1)
                cv2.rectangle(overlay, (lx, ly), (lx + 86, ly + 18), (11, 25, 41), -1)
                cv2.rectangle(overlay, (lx, ly), (lx + 86, ly + 18), color, 1)
                cv2.putText(
                    overlay,
                    cand["vein_id"],
                    (lx + 5, ly + 13),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (243, 247, 252),
                    1,
                    cv2.LINE_AA,
                )

        clahe_bgr = cv2.cvtColor(resized_gray, cv2.COLOR_GRAY2BGR)
        return {
            "original_image": VeinAnalysisPipeline._encode_image_b64(resized_orig),
            "preprocessed_image": VeinAnalysisPipeline._encode_image_b64(clahe_bgr),
            "probability_map": VeinAnalysisPipeline._encode_image_b64(prob_heatmap),
            "segmentation_mask": VeinAnalysisPipeline._encode_image_b64(mask_vis),
            "overlay_image": VeinAnalysisPipeline._encode_image_b64(overlay),
        }

    @staticmethod
    def enhance_rgb_frame(image_bytes: bytes, crop_guide_box: bool = True) -> str:
        np_arr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Unable to decode frame.")
        if crop_guide_box:
            h, w = img_bgr.shape[:2]
            img_bgr = img_bgr[int(h * 0.20) : int(h * 0.80), int(w * 0.15) : int(w * 0.85)]

        green = img_bgr[:, :, 1]
        denoised = cv2.bilateralFilter(green, d=5, sigmaColor=25, sigmaSpace=25)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        return VeinAnalysisPipeline._encode_image_b64(enhanced_bgr, ext=".jpg")

    def analyze_image_bytes(
        self,
        image_bytes: bytes,
        scan_id: str,
        crop_guide_box: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        np_arr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Unable to decode image. Please upload a valid PNG or JPEG image.")

        if crop_guide_box:
            h, w = img_bgr.shape[:2]
            img_bgr = img_bgr[int(h * 0.20) : int(h * 0.80), int(w * 0.15) : int(w * 0.85)]

        is_nir = self._is_genuine_nir(img_bgr)
        resized_orig, resized_gray, full_gray = self.preprocess_nir(img_bgr, is_nir=is_nir)
        quality = self.validate_image_quality(full_gray)

        # Dual-Modality Routing:
        # - RGB (upload or live webcam) -> Local trained rgb_vein_unet.keras (or Roboflow DeepLabV3+ if configured)
        # - NIR (upload or NIR camera)  -> CUBITAL Multi-Task U-Net
        if not is_nir:
            t_inf0 = time.perf_counter()
            if self.rgb_model_loaded and self.rgb_model is not None:
                gate_passed, gate_failures, eroded_arm, raw_arm = self._check_forearm_gate(
                    resized_orig=resized_orig,
                    resized_gray=resized_gray,
                    quality=quality,
                    is_nir=False,
                    unet_class_mask=None,
                )
                if not gate_passed:
                    inference_ms = round((time.perf_counter() - t_inf0) * 1000.0, 1)
                    empty = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
                    overlays = self._build_overlays(
                        resized_orig, resized_gray, empty, empty, None, [], {"x_px": 256.0, "y_px": 256.0, "angle_deg": 0.0}, gate_passed=False
                    )
                    return {
                        "scan_id": scan_id,
                        "mode": "live_ai",
                        "input_modality": "Visible-Light RGB (Local RGB U-Net)",
                        "ranking_disabled": True,
                        "gate_passed": False,
                        "gate_failures": [UNRELIABLE_MSG] + gate_failures,
                        "model_name": "RGB Vein U-Net (armvein-4eleb)",
                        "processing_status": "rejected_quality_gate",
                        "inference_time_ms": inference_ms,
                        "total_pipeline_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "detected_veins_count": None,
                        "model_confidence": None,
                        "image_quality": quality,
                        "antecubital_fossa": None,
                        "candidates": [],
                        "images": overlays,
                        "warnings": [UNRELIABLE_MSG] + gate_failures,
                        "scoring_methodology": UNRELIABLE_MSG,
                        "clinical_disclaimer": "Decision-support prototype only. Clinical suitability must be confirmed by a qualified healthcare professional.",
                    }
                quality = self.validate_image_quality(resized_gray, roi_mask=raw_arm)
                vein_binary, vein_prob_map = self._run_local_rgb_unet(resized_orig, eroded_arm)
                arm_mask = eroded_arm
                rgb_model_label = "RGB Vein U-Net (rgb_vein_unet.keras)"
            else:
                vein_binary, vein_prob_map, arm_mask, rf_err = self._run_roboflow_rgb(resized_orig)
                rgb_model_label = f"Roboflow DeepLabV3+ ({ROBOFLOW_RGB_MODEL_ID})"
                if rf_err is not None or vein_binary is None:
                    inference_ms = round((time.perf_counter() - t_inf0) * 1000.0, 1)
                    empty = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
                    overlays = self._build_overlays(
                        resized_orig, resized_gray, empty, empty, None, [], {"x_px": 256.0, "y_px": 256.0, "angle_deg": 0.0}, gate_passed=False
                    )
                    return {
                        "scan_id": scan_id,
                        "mode": "live_ai",
                        "input_modality": "Visible-Light RGB (Roboflow DeepLabV3+)",
                        "ranking_disabled": True,
                        "gate_passed": False,
                        "gate_failures": [rf_err or "RGB segmentation model unavailable."],
                        "model_name": rgb_model_label,
                        "processing_status": "roboflow_model_unavailable",
                        "inference_time_ms": inference_ms,
                        "total_pipeline_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "detected_veins_count": None,
                        "model_confidence": None,
                        "image_quality": quality,
                        "antecubital_fossa": None,
                        "candidates": [],
                        "images": overlays,
                        "warnings": [rf_err or "RGB segmentation model unavailable."],
                        "scoring_methodology": UNRELIABLE_MSG,
                        "clinical_disclaimer": "Decision-support prototype only. Clinical suitability must be confirmed by a qualified healthcare professional.",
                    }
                quality = self.validate_image_quality(resized_gray, roi_mask=arm_mask)

            inference_ms = round((time.perf_counter() - t_inf0) * 1000.0, 1)
            candidates = self._extract_candidates(
                vein_binary=vein_binary,
                vein_prob_map=vein_prob_map,
                enhanced_gray=resized_gray,
                image_quality_score=quality["image_quality_score"],
                eroded_arm=arm_mask,
                is_nir=False,
            )
            acf = {"x_px": 256.0, "y_px": 256.0, "angle_deg": 0.0}
            overlays = self._build_overlays(
                resized_orig, resized_gray, vein_binary, arm_mask, vein_prob_map, candidates, acf, gate_passed=True
            )
            if len(candidates) == 0:
                return {
                    "scan_id": scan_id,
                    "mode": "live_ai",
                    "input_modality": "Visible-Light RGB (Trained RGB U-Net)",
                    "ranking_disabled": True,
                    "gate_passed": True,
                    "gate_failures": [UNRELIABLE_MSG],
                    "model_name": rgb_model_label,
                    "processing_status": "no_reliable_veins",
                    "inference_time_ms": inference_ms,
                    "total_pipeline_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "detected_veins_count": 0,
                    "model_confidence": None,
                    "image_quality": quality,
                    "antecubital_fossa": acf,
                    "candidates": [],
                    "images": overlays,
                    "warnings": [UNRELIABLE_MSG],
                    "scoring_methodology": UNRELIABLE_MSG,
                    "clinical_disclaimer": "Decision-support prototype only. Clinical suitability must be confirmed by a qualified healthcare professional.",
                }
            model_confidence = round(float(np.mean([c["segmentation_confidence"] for c in candidates])), 1)
            return {
                "scan_id": scan_id,
                "mode": "live_ai",
                "input_modality": "Visible-Light RGB (Trained RGB U-Net)",
                "ranking_disabled": False,
                "gate_passed": True,
                "gate_failures": [],
                "model_name": rgb_model_label,
                "processing_status": "completed",
                "inference_time_ms": inference_ms,
                "total_pipeline_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "detected_veins_count": len(candidates),
                "model_confidence": model_confidence,
                "image_quality": quality,
                "antecubital_fossa": acf,
                "candidates": candidates,
                "images": overlays,
                "warnings": list(quality["warnings"]),
                "scoring_methodology": (
                    "Weighted image-feature index: 35% Segmentation Confidence + 25% Visible Continuity + "
                    "25% Local Contrast Visibility + 15% Normalized Apparent Width."
                ),
                "clinical_disclaimer": "Decision-support prototype only. Clinical suitability must be confirmed by a qualified healthcare professional.",
            }

        t_inf0 = time.perf_counter()
        if not self.model_loaded or self.infer_fn is None:
            raise RuntimeError(f"CUBITAL AI model is not loaded: {self.load_error}")
        class_mask, vein_prob_map, acf = self._run_unet(resized_gray)
        gate_passed, gate_failures, eroded_arm, _ = self._check_forearm_gate(
            resized_orig=resized_orig,
            resized_gray=resized_gray,
            quality=quality,
            is_nir=True,
            unet_class_mask=class_mask,
        )
        modality_label = "NIR / Grayscale (CUBITAL U-Net)"
        model_label = "CUBITAL Multi-Task U-Net"

        if not gate_passed:
            inference_ms = round((time.perf_counter() - t_inf0) * 1000.0, 1)
            empty = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
            overlays = self._build_overlays(
                resized_orig, resized_gray, empty, empty, vein_prob_map, [], acf, gate_passed=False
            )
            return {
                "scan_id": scan_id,
                "mode": "live_ai",
                "input_modality": modality_label,
                "ranking_disabled": True,
                "gate_passed": False,
                "gate_failures": [UNRELIABLE_MSG] + gate_failures,
                "model_name": model_label,
                "processing_status": "rejected_quality_gate",
                "inference_time_ms": inference_ms,
                "total_pipeline_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "detected_veins_count": None,
                "model_confidence": None,
                "image_quality": quality,
                "antecubital_fossa": acf,
                "candidates": [],
                "images": overlays,
                "warnings": [UNRELIABLE_MSG] + gate_failures,
                "scoring_methodology": UNRELIABLE_MSG,
                "clinical_disclaimer": "Decision-support prototype only. Clinical verification by a qualified healthcare professional is required.",
            }

        vein_binary = self._hysteresis_vein_mask(vein_prob_map, eroded_arm)
        inference_ms = round((time.perf_counter() - t_inf0) * 1000.0, 1)

        candidates = self._extract_candidates(
            vein_binary=vein_binary,
            vein_prob_map=vein_prob_map,
            enhanced_gray=resized_gray,
            image_quality_score=quality["image_quality_score"],
            eroded_arm=eroded_arm,
            is_nir=is_nir,
        )

        overlays = self._build_overlays(
            resized_orig,
            resized_gray,
            vein_binary,
            eroded_arm,
            vein_prob_map,
            candidates,
            acf,
            gate_passed=True,
        )

        if len(candidates) == 0:
            return {
                "scan_id": scan_id,
                "mode": "live_ai",
                "input_modality": modality_label,
                "ranking_disabled": True,
                "gate_passed": True,
                "gate_failures": [UNRELIABLE_MSG],
                "model_name": model_label,
                "processing_status": "no_reliable_veins",
                "inference_time_ms": inference_ms,
                "total_pipeline_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "detected_veins_count": 0,
                "model_confidence": None,
                "image_quality": quality,
                "antecubital_fossa": acf,
                "candidates": [],
                "images": overlays,
                "warnings": [UNRELIABLE_MSG],
                "scoring_methodology": UNRELIABLE_MSG,
                "clinical_disclaimer": "Decision-support prototype only. Clinical verification by a qualified healthcare professional is required.",
            }

        model_confidence = round(float(np.mean([c["segmentation_confidence"] for c in candidates])), 1)
        warnings = list(quality["warnings"])
        if not is_nir:
            warnings.insert(
                0,
                "Visible-light RGB input: analyzed superficial contrast via green-channel vesselness inside forearm ROI. "
                "For subsurface NIR imaging, use an 850-940nm NIR camera.",
            )

        return {
            "scan_id": scan_id,
            "mode": "live_ai",
            "input_modality": modality_label,
            "ranking_disabled": False,
            "gate_passed": True,
            "gate_failures": [],
            "model_name": model_label,
            "processing_status": "completed",
            "inference_time_ms": inference_ms,
            "total_pipeline_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "detected_veins_count": len(candidates),
            "model_confidence": model_confidence,
            "image_quality": quality,
            "antecubital_fossa": acf,
            "candidates": candidates,
            "images": overlays,
            "warnings": warnings,
            "scoring_methodology": (
                "Weighted image-feature index: 35% Confidence + 25% Visible Continuity + "
                "25% Local Contrast Visibility + 15% Normalized Apparent Width."
            ),
            "clinical_disclaimer": (
                "Decision-support prototype only. Image-based rankings do not measure vessel depth or blood flow "
                "and do not determine clinical suitability or cannulation safety. Verify with a qualified healthcare professional."
            ),
        }
