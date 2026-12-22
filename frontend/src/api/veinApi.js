import { jsPDF } from 'jspdf';

const API_BASE = '/api';

export async function checkBackendHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(2500) });
    if (!res.ok) return { online: false, model_loaded: false };
    const data = await res.json();
    return { online: true, ...data };
  } catch {
    return { online: false, model_loaded: false };
  }
}

export async function fetchSampleImages() {
  const res = await fetch(`${API_BASE}/samples`);
  if (!res.ok) throw new Error('Failed to load CUBITAL sample images');
  const data = await res.json();
  return data.samples || [];
}

export async function analyzeVeinImage(
  fileOrBlob,
  filename = 'forearm_scan.png',
  { cropGuideBox = false } = {}
) {
  const form = new FormData();
  form.append('file', fileOrBlob, filename);
  form.append('crop_guide_box', cropGuideBox ? 'true' : 'false');
  const res = await fetch(`${API_BASE}/vein/analyze`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Analysis failed (${res.status})`);
  }
  return res.json();
}

export async function detectVeinsOnly(fileOrBlob, filename = 'forearm_scan.png') {
  const form = new FormData();
  form.append('file', fileOrBlob, filename);
  const res = await fetch(`${API_BASE}/vein/detect`, { method: 'POST', body: form });
  if (!res.ok) throw new Error('Detection endpoint failed');
  return res.json();
}

export async function segmentVeinsOnly(fileOrBlob, filename = 'forearm_scan.png') {
  const form = new FormData();
  form.append('file', fileOrBlob, filename);
  const res = await fetch(`${API_BASE}/vein/segment`, { method: 'POST', body: form });
  if (!res.ok) throw new Error('Segmentation endpoint failed');
  return res.json();
}

export async function fetchScanResult(scanId) {
  const res = await fetch(`${API_BASE}/vein/results/${encodeURIComponent(scanId)}`);
  if (!res.ok) throw new Error(`Scan ${scanId} not found`);
  return res.json();
}

export async function fetchScanHistory() {
  const res = await fetch(`${API_BASE}/scans`);
  if (!res.ok) throw new Error('Failed to fetch scan history');
  const data = await res.json();
  return data.scans || [];
}

export async function downloadPdfReport(scanRecord) {
  // Try backend PDF generator first for live scans
  if (scanRecord?.mode === 'live_ai' && scanRecord?.scan_id) {
    try {
      const res = await fetch(`${API_BASE}/reports/${encodeURIComponent(scanRecord.scan_id)}`);
      if (res.ok) {
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${scanRecord.scan_id}_report.pdf`;
        a.click();
        URL.revokeObjectURL(url);
        return;
      }
    } catch {
      // Fall back to client-side jsPDF generation
    }
  }

  // Client-side PDF fallback (works for both live & demonstration mode)
  const doc = new jsPDF();
  doc.setFillColor(7, 17, 31);
  doc.rect(0, 0, 210, 26, 'F');
  doc.setTextColor(0, 212, 255);
  doc.setFontSize(15);
  doc.text('VEINVISION AI  |  Vascular Candidate Assessment Report', 12, 12);
  doc.setTextColor(200, 215, 230);
  doc.setFontSize(9);
  doc.text(
    scanRecord.mode === 'demo'
      ? 'DEMONSTRATION MODE REPORT - Simulated Sample Data (Not Patient Measurements)'
      : 'Decision-Support Prototype - Non-Diagnostic Image Analysis',
    12,
    20
  );

  doc.setTextColor(20, 30, 45);
  doc.setFontSize(11);
  doc.text('1. Scan Summary', 12, 36);
  doc.setFontSize(9.5);
  doc.text(`Scan ID: ${scanRecord.scan_id}   |   Date/Time: ${scanRecord.created_at}`, 12, 43);
  doc.text(
    `Detected Veins: ${scanRecord.detected_veins_count}   |   Model Confidence: ${scanRecord.model_confidence}%   |   Image Quality: ${scanRecord.image_quality?.image_quality_score ?? 'N/A'}/100`,
    12,
    50
  );
  doc.text(`Inference Time: ${scanRecord.inference_time_ms} ms   |   Mode: ${scanRecord.mode}`, 12, 57);

  let y = 68;
  if (scanRecord.images?.original_image && scanRecord.images?.overlay_image) {
    try {
      doc.addImage(scanRecord.images.original_image, 'PNG', 12, y, 86, 86);
      doc.addImage(scanRecord.images.overlay_image, 'PNG', 110, y, 86, 86);
      y += 92;
    } catch {
      y += 4;
    }
  }

  doc.setFontSize(11);
  doc.text('2. Candidate Ranking & Extracted Features', 12, y);
  y += 7;
  doc.setFontSize(8.5);
  (scanRecord.candidates || []).forEach((c) => {
    doc.text(
      `#${c.rank} ${c.vein_id} | Score: ${c.assessment_score}/100 | Conf: ${c.segmentation_confidence}% | Width: ${c.apparent_width_px}px | Continuity: ${c.visible_continuity}% | Visibility: ${c.visibility_score}%`,
      12,
      y
    );
    y += 6;
  });

  y += 6;
  doc.setFontSize(9);
  doc.setTextColor(150, 80, 0);
  doc.text('Clinical Verification Disclaimer:', 12, y);
  y += 5;
  doc.setFontSize(8);
  doc.setTextColor(40, 40, 40);
  doc.text(
    'This prototype does not measure vessel depth or blood flow and does not determine clinical suitability or cannulation safety. Clinical verification by a qualified healthcare professional is required.',
    12,
    y,
    { maxWidth: 185 }
  );

  doc.save(`${scanRecord.scan_id}_report.pdf`);
}
