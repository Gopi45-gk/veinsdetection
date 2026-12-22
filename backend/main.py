import json
import os
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List
import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from backend.cv_pipeline import VeinAnalysisPipeline
from backend.report_generator import generate_scan_pdf
from evaluate_model import (
    compute_binary_metrics,
    preprocess_binary_mask,
    preprocess_for_cubital,
)

app = FastAPI(
    title="VEINVISION AI API",
    description="OpenCV + CUBITAL Multi-Task U-Net backend for forearm vein segmentation and candidate assessment.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = VeinAnalysisPipeline()
SCAN_STORE: Dict[str, Dict[str, Any]] = {}


def _new_scan_id() -> str:
    return f"VV-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": pipeline.model_loaded,
        "model_error": pipeline.load_error,
        "scans_cached": len(SCAN_STORE),
    }


@app.get("/api/samples")
def list_sample_images() -> Dict[str, Any]:
    return {"samples": pipeline.get_sample_images()}


@app.post("/api/vein/enhance")
async def enhance_rgb_view(
    file: UploadFile = File(...),
    crop_guide_box: bool = Form(True),
) -> Dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty frame.")
    try:
        enhanced_b64 = pipeline.enhance_rgb_frame(raw, crop_guide_box=crop_guide_box)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "enhanced_image": enhanced_b64,
        "label": "Contrast enhancement only. Not vein detection.",
    }


@app.post("/api/vein/analyze")
async def analyze_veins(
    file: UploadFile = File(...),
    crop_guide_box: bool = Form(False),
) -> Dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    scan_id = _new_scan_id()
    try:
        result = pipeline.analyze_image_bytes(
            raw,
            scan_id=scan_id,
            crop_guide_box=crop_guide_box,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    result["created_at"] = datetime.now(timezone.utc).isoformat()
    result["image_reference"] = file.filename or "captured_frame.png"
    SCAN_STORE[scan_id] = result
    return result


@app.post("/api/vein/detect")
async def detect_veins(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    scan_id = _new_scan_id()
    result = pipeline.analyze_image_bytes(raw, scan_id=scan_id)
    result["created_at"] = datetime.now(timezone.utc).isoformat()
    result["image_reference"] = file.filename or "captured_frame.png"
    SCAN_STORE[scan_id] = result
    return {
        "scan_id": scan_id,
        "detected_veins_count": result["detected_veins_count"],
        "candidates": result["candidates"],
        "antecubital_fossa": result["antecubital_fossa"],
        "warnings": result["warnings"],
    }


@app.post("/api/vein/segment")
async def segment_veins(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    scan_id = _new_scan_id()
    result = pipeline.analyze_image_bytes(raw, scan_id=scan_id)
    result["created_at"] = datetime.now(timezone.utc).isoformat()
    result["image_reference"] = file.filename or "captured_frame.png"
    SCAN_STORE[scan_id] = result
    return {
        "scan_id": scan_id,
        "images": result["images"],
        "model_confidence": result["model_confidence"],
        "inference_time_ms": result["inference_time_ms"],
    }


@app.get("/api/vein/results/{scan_id}")
def get_scan_results(scan_id: str) -> Dict[str, Any]:
    if scan_id not in SCAN_STORE:
        raise HTTPException(status_code=404, detail=f"Scan '{scan_id}' not found.")
    return SCAN_STORE[scan_id]


@app.get("/api/scans")
def list_scans() -> Dict[str, List[Dict[str, Any]]]:
    summaries = []
    for sid, rec in reversed(list(SCAN_STORE.items())):
        summaries.append({
            "scan_id": sid,
            "created_at": rec.get("created_at"),
            "image_reference": rec.get("image_reference"),
            "detected_veins_count": rec.get("detected_veins_count", 0),
            "model_confidence": rec.get("model_confidence", 0),
            "image_quality_score": rec.get("image_quality", {}).get("image_quality_score", 0),
            "processing_status": rec.get("processing_status", "completed"),
            "inference_time_ms": rec.get("inference_time_ms", 0),
            "thumbnail": rec.get("images", {}).get("overlay_image", ""),
        })
    return {"scans": summaries}


@app.get("/api/reports/{scan_id}")
def download_report(scan_id: str) -> Response:
    if scan_id not in SCAN_STORE:
        raise HTTPException(status_code=404, detail=f"Scan '{scan_id}' not found.")
    pdf_bytes = generate_scan_pdf(SCAN_STORE[scan_id])
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{scan_id}_report.pdf"'},
    )


@app.get("/api/evaluation")
def get_baseline_evaluation() -> Dict[str, Any]:
    eval_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evaluation_results.json")
    if os.path.exists(eval_path):
        with open(eval_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"summary": None, "per_image": []}


@app.post("/api/vein/evaluate")
async def evaluate_pair(
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
) -> Dict[str, Any]:
    if not pipeline.model_loaded or pipeline.infer_fn is None:
        raise HTTPException(status_code=503, detail="CUBITAL model is not loaded.")

    img_bytes = await image.read()
    mask_bytes = await mask.read()
    img_bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    mask_gray = cv2.imdecode(np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img_bgr is None or mask_gray is None:
        raise HTTPException(status_code=400, detail="Invalid image or ground-truth mask file.")

    norm_img = preprocess_for_cubital(img_bgr, apply_clahe=True)
    # If mask has CUBITAL class values {0,1,2} only, treat class 2 as vein; otherwise > 0 binary
    unique_vals = set(np.unique(mask_gray).tolist())
    vein_val = 2 if unique_vals.issubset({0, 1, 2}) and 2 in unique_vals else None
    gt_vein = preprocess_binary_mask(mask_gray, vein_pixel_value=vein_val)

    batch = tf.convert_to_tensor(norm_img[np.newaxis, ..., np.newaxis], dtype=tf.float32)
    outputs = pipeline.infer_fn(keras_tensor=batch)
    logits = outputs["output_0"].numpy()[0]
    pred_vein = (np.argmax(logits, axis=-1) == 2).astype(np.uint8)

    metrics = compute_binary_metrics(pred_vein, gt_vein)
    return {
        "image_name": image.filename,
        "mask_name": mask.filename,
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
        "pred_mask_b64": pipeline._encode_image_b64((pred_vein * 255).astype(np.uint8)),
        "gt_mask_b64": pipeline._encode_image_b64((gt_vein * 255).astype(np.uint8)),
    }
