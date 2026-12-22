import io
import os
import base64
import tempfile
from typing import Dict, Any
from fpdf import FPDF


def _b64_to_temp_png(data_url: str) -> str:
    header, b64 = data_url.split(",", 1) if "," in data_url else ("", data_url)
    raw = base64.b64decode(b64)
    fd, path = tempfile.mkstemp(suffix=".png")
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
    return path


def generate_scan_pdf(scan_record: Dict[str, Any]) -> bytes:
    """Generate a clinical-style PDF assessment report for a completed vein scan."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Header bar
    pdf.set_fill_color(7, 17, 31)
    pdf.rect(0, 0, 210, 26, "F")
    pdf.set_text_color(0, 212, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(12, 7)
    pdf.cell(0, 8, "VEINVISION AI  |  Vascular Candidate Assessment Report", ln=True)
    pdf.set_text_color(200, 215, 230)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_x(12)
    pdf.cell(0, 5, "Decision-Support Prototype - Non-Diagnostic Image Analysis", ln=True)

    pdf.ln(10)
    pdf.set_text_color(20, 30, 45)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "1. Scan Metadata & Quality Summary", ln=True)

    pdf.set_font("Helvetica", "", 9.5)
    meta_lines = [
        f"Scan ID: {scan_record.get('scan_id', 'N/A')}    |    Timestamp (UTC): {scan_record.get('created_at', 'N/A')}",
        f"Model: {scan_record.get('model_name', 'CUBITAL Multi-Task U-Net')}    |    Inference Time: {scan_record.get('inference_time_ms', 'N/A')} ms",
        f"Detected Vein Candidates: {scan_record.get('detected_veins_count', 0)}    |    Mean Model Confidence: {scan_record.get('model_confidence', 0)}%",
        f"Image Quality Score: {scan_record.get('image_quality', {}).get('image_quality_score', 'N/A')}/100    |    Status: {scan_record.get('processing_status', 'completed')}",
    ]
    for line in meta_lines:
        pdf.cell(0, 5.5, line, ln=True)

    # Images side-by-side
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "2. Acquired & Segmented Imagery", ln=True)

    temp_files = []
    try:
        images = scan_record.get("images", {})
        orig_url = images.get("original_image", "")
        overlay_url = images.get("overlay_image") or images.get("segmentation_mask", "")

        y_img = pdf.get_y() + 2
        if orig_url:
            p1 = _b64_to_temp_png(orig_url)
            temp_files.append(p1)
            pdf.image(p1, x=14, y=y_img, w=86)
        if overlay_url:
            p2 = _b64_to_temp_png(overlay_url)
            temp_files.append(p2)
            pdf.image(p2, x=110, y=y_img, w=86)

        pdf.set_y(y_img + 88)
        pdf.set_font("Helvetica", "I", 8.5)
        pdf.cell(95, 5, "Original / Cropped Input Image", align="C")
        pdf.cell(95, 5, "AI Segmentation, Centerlines & Candidate Labels", align="C", ln=True)
    finally:
        for tf_path in temp_files:
            if os.path.exists(tf_path):
                try:
                    os.remove(tf_path)
                except OSError:
                    pass

    # Candidate table
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "3. Candidate Ranking & Extracted Image Features", ln=True)

    # Table header
    pdf.set_fill_color(16, 35, 56)
    pdf.set_text_color(243, 247, 252)
    pdf.set_font("Helvetica", "B", 8.5)
    headers = [("Rank", 14), ("ID", 16), ("Score", 22), ("Conf (%)", 24), ("Width (px)", 26), ("Continuity", 26), ("Visibility", 26), ("Quality", 26)]
    for label, w in headers:
        pdf.cell(w, 6.5, label, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_text_color(20, 30, 45)
    pdf.set_font("Helvetica", "", 8.5)
    candidates = scan_record.get("candidates", [])
    if not candidates:
        pdf.cell(180, 7, "No vein candidates detected above minimum segmentation threshold.", border=1, align="C", ln=True)
    else:
        for c in candidates:
            pdf.cell(14, 6, f"#{c.get('rank', '-')}", border=1, align="C")
            pdf.cell(16, 6, str(c.get("vein_id", "-")), border=1, align="C")
            pdf.cell(22, 6, str(c.get("assessment_score", "-")), border=1, align="C")
            pdf.cell(24, 6, f"{c.get('segmentation_confidence', '-')}%", border=1, align="C")
            pdf.cell(26, 6, str(c.get("apparent_width_px", "-")), border=1, align="C")
            pdf.cell(26, 6, f"{c.get('visible_continuity', '-')}%", border=1, align="C")
            pdf.cell(26, 6, f"{c.get('visibility_score', '-')}%", border=1, align="C")
            pdf.cell(26, 6, str(c.get("image_quality", "-")), border=1, align="C")
            pdf.ln()

    # Explainable rationale
    if candidates:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, "4. Explainable AI Assessment Notes", ln=True)
        pdf.set_font("Helvetica", "", 8.5)
        for c in candidates[:4]:
            pdf.multi_cell(0, 4.5, f"- {c.get('vein_id')}: {c.get('rationale', '')}")

    # Clinical Safety Disclaimer
    pdf.ln(4)
    pdf.set_fill_color(255, 245, 225)
    pdf.set_draw_color(245, 185, 66)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(0, 6, "5. Limitations & Clinical Verification Disclaimer", border="TLR", fill=True, ln=True)
    pdf.set_font("Helvetica", "", 8)
    disclaimer = (
        "IMPORTANT: VEINVISION AI is an investigational medical decision-support prototype. "
        "It does NOT measure physical vessel depth, venous pressure, or blood flow, and does NOT "
        "independently determine clinical suitability or safety for venipuncture or cannulation. "
        "All automated detections, feature estimates, and rankings must be verified by a qualified "
        "healthcare professional prior to any clinical action."
    )
    pdf.multi_cell(0, 4.2, disclaimer, border="BLR", fill=True)

    return bytes(pdf.output())
