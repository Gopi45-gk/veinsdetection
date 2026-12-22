import React, { useRef, useState, useEffect } from 'react';
import {
  Camera,
  Upload,
  Play,
  Square,
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Layers,
  SplitSquareHorizontal,
  Sparkles,
} from 'lucide-react';

export default function ImageWorkspace({
  scanResult,
  samples = [],
  isAnalyzing,
  selectedVeinId,
  onSelectVein,
  onAnalyzeBlob,
  onLiveFrameResult,
  onStopAnalysis,
  onLoadSample,
  onClearScan,
}) {
  const fileInputRef = useRef(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [cameras, setCameras] = useState([]);
  const [selectedCameraId, setSelectedCameraId] = useState('');
  const [viewMode, setViewMode] = useState('ai'); // 'ai' | 'nir_camera' | 'rgb_enhanced'
  const [liveEnhancedUrl, setLiveEnhancedUrl] = useState('');
  const [liveResult, setLiveResult] = useState(null);
  const enhanceInFlightRef = useRef(false);
  const liveAiInFlightRef = useRef(false);
  const prevAnchorsRef = useRef([]); // Temporal tracking for stable Vein 1..N labels
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });

  const [showOverlay, setShowOverlay] = useState(true);
  const [showProbMap, setShowProbMap] = useState(false);
  const [showMask, setShowMask] = useState(true);
  const [showCenterlines, setShowCenterlines] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [compareMode, setCompareMode] = useState(false);
  const [splitPct, setSplitPct] = useState(50);

  const [pendingPreviewUrl, setPendingPreviewUrl] = useState('');
  const [pendingBlob, setPendingBlob] = useState(null);
  const [pendingName, setPendingName] = useState('forearm_scan.png');

  useEffect(() => {
    const loadCameras = async () => {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter((d) => d.kind === 'videoinput');
        setCameras(videoDevices);
        if (videoDevices.length > 0 && !selectedCameraId) {
          setSelectedCameraId(videoDevices[0].deviceId);
        }
      } catch {
        // Ignore if enumerateDevices is unavailable
      }
    };
    loadCameras();
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  const startCamera = async () => {
    setCameraError('');
    try {
      const videoConstraint = selectedCameraId
        ? { deviceId: { exact: selectedCameraId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'environment' };
      const stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint });
      streamRef.current = stream;
      setCameraActive(true);
      // Refresh device labels after permission is granted
      navigator.mediaDevices.enumerateDevices().then((devices) => {
        setCameras(devices.filter((d) => d.kind === 'videoinput'));
      }).catch(() => {});
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      }, 60);
    } catch {
      setCameraError('Camera unavailable or permission denied. Select another camera, upload an image, or use a CUBITAL NIR sample.');
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraActive(false);
    setLiveEnhancedUrl('');
    setLiveResult(null);
    prevAnchorsRef.current = [];
  };

  // Real-time continuous AI detection loop when Live Camera is active in AI / NIR Camera mode
  useEffect(() => {
    if (!cameraActive || viewMode === 'rgb_enhanced') {
      return;
    }
    let cancelled = false;
    const intervalId = setInterval(() => {
      if (cancelled || liveAiInFlightRef.current || !videoRef.current) return;
      const video = videoRef.current;
      if (!video.videoWidth || !video.videoHeight) return;

      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const sx = Math.round(vw * 0.15);
      const sy = Math.round(vh * 0.20);
      const sw = Math.round(vw * 0.70);
      const sh = Math.round(vh * 0.60);

      const canvas = document.createElement('canvas');
      canvas.width = sw;
      canvas.height = sh;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, sx, sy, sw, sh, 0, 0, sw, sh);

      liveAiInFlightRef.current = true;
      canvas.toBlob(async (blob) => {
        try {
          if (!blob || cancelled) return;
          const form = new FormData();
          form.append('file', blob, 'live_camera_frame.png');
          form.append('crop_guide_box', 'false');
          const res = await fetch('/api/vein/analyze', { method: 'POST', body: form });
          if (res.ok && !cancelled) {
            const data = await res.json();
            // Nearest-centroid temporal label stabilization to prevent flickering
            if (data.candidates?.length && prevAnchorsRef.current.length) {
              const used = new Set();
              data.candidates.forEach((cand) => {
                const [cx, cy] = cand.anchor || cand.centroid || [0, 0];
                let bestId = null;
                let bestDist = 48; // max pixel drift per frame
                prevAnchorsRef.current.forEach((prev) => {
                  if (used.has(prev.vein_id)) return;
                  const d = Math.hypot(cx - prev.x, cy - prev.y);
                  if (d < bestDist) {
                    bestDist = d;
                    bestId = prev.vein_id;
                  }
                });
                if (bestId) {
                  cand.vein_id = bestId;
                  used.add(bestId);
                }
              });
            }
            if (data.candidates?.length) {
              prevAnchorsRef.current = data.candidates.map((c) => ({
                vein_id: c.vein_id,
                x: (c.anchor || c.centroid || [0, 0])[0],
                y: (c.anchor || c.centroid || [0, 0])[1],
              }));
            } else {
              prevAnchorsRef.current = [];
            }
            setLiveResult(data);
            onLiveFrameResult?.(data);
          }
        } catch {
          // Ignore transient frame errors
        } finally {
          liveAiInFlightRef.current = false;
        }
      }, 'image/png');
    }, 320);

    return () => {
      cancelled = true;
      clearInterval(intervalId);
    };
  }, [cameraActive, viewMode]);

  // Live RGB Enhanced View streaming loop (crop guide box -> green channel -> denoise -> CLAHE)
  useEffect(() => {
    if (!cameraActive || viewMode !== 'rgb_enhanced') {
      return;
    }
    let cancelled = false;
    const intervalId = setInterval(() => {
      if (cancelled || enhanceInFlightRef.current || !videoRef.current) return;
      const video = videoRef.current;
      if (!video.videoWidth || !video.videoHeight) return;

      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const sx = Math.round(vw * 0.15);
      const sy = Math.round(vh * 0.20);
      const sw = Math.round(vw * 0.70);
      const sh = Math.round(vh * 0.60);

      const canvas = document.createElement('canvas');
      canvas.width = sw;
      canvas.height = sh;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, sx, sy, sw, sh, 0, 0, sw, sh);

      enhanceInFlightRef.current = true;
      canvas.toBlob(async (blob) => {
        try {
          if (!blob || cancelled) return;
          const form = new FormData();
          form.append('file', blob, 'live_frame.jpg');
          form.append('crop_guide_box', 'false'); // already cropped to guide box above
          const res = await fetch('/api/vein/enhance', { method: 'POST', body: form });
          if (res.ok) {
            const data = await res.json();
            if (!cancelled && data.enhanced_image) {
              setLiveEnhancedUrl(data.enhanced_image);
            }
          }
        } catch {
          // Ignore transient frame errors
        } finally {
          enhanceInFlightRef.current = false;
        }
      }, 'image/jpeg', 0.85);
    }, 110);

    return () => {
      cancelled = true;
      clearInterval(intervalId);
    };
  }, [cameraActive, viewMode]);

  const captureFromCamera = () => {
    if (!videoRef.current) return;
    const video = videoRef.current;
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    // Crop strictly to the Forearm Guide Box (x: 15%..85%, y: 20%..80%) before preprocessing
    const sx = Math.round(vw * 0.15);
    const sy = Math.round(vh * 0.20);
    const sw = Math.round(vw * 0.70);
    const sh = Math.round(vh * 0.60);
    const canvas = document.createElement('canvas');
    canvas.width = sw;
    canvas.height = sh;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, sx, sy, sw, sh, 0, 0, sw, sh);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      setPendingPreviewUrl(url);
      setPendingBlob(blob);
      const fname = `camera_capture_${Date.now()}.png`;
      setPendingName(fname);
      stopCamera();
      onAnalyzeBlob(blob, fname, { cropGuideBox: false });
    }, 'image/png');
  };

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPendingPreviewUrl(url);
    setPendingBlob(file);
    setPendingName(file.name);
    stopCamera();
    if (viewMode === 'rgb_enhanced') {
      const form = new FormData();
      form.append('file', file, file.name);
      form.append('crop_guide_box', 'true');
      const res = await fetch('/api/vein/enhance', { method: 'POST', body: form }).catch(() => null);
      if (res?.ok) {
        const data = await res.json();
        setLiveEnhancedUrl(data.enhanced_image || '');
      }
      return;
    }
    onAnalyzeBlob(file, file.name);
  };

  const originalSrc = scanResult?.images?.original_image || pendingPreviewUrl;
  const overlaySrc =
    showProbMap && scanResult?.gate_passed !== false && scanResult?.images?.probability_map
      ? scanResult.images.probability_map
      : (showMask ? scanResult?.images?.overlay_image : scanResult?.images?.preprocessed_image) ||
        originalSrc;

  const candidates = scanResult?.candidates || [];

  return (
    <div className="space-y-3">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 p-2.5 rounded-xl bg-[#0B1929] border border-[#00D4FF]/20">
        <div className="flex flex-wrap items-center gap-2">
          {/* Mode Switcher: AI Detection | NIR Camera | RGB Enhanced View */}
          <div className="inline-flex rounded-lg bg-[#07111F] p-0.5 border border-[#00D4FF]/25">
            <button
              onClick={() => setViewMode('ai')}
              className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                viewMode === 'ai'
                  ? 'bg-[#00D4FF] text-[#07111F] font-semibold'
                  : 'text-[#F3F7FC]/75 hover:text-[#F3F7FC]'
              }`}
            >
              Image Upload AI
            </button>
            <button
              onClick={() => setViewMode('nir_camera')}
              className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                viewMode === 'nir_camera'
                  ? 'bg-[#268FFF] text-[#F3F7FC] font-semibold'
                  : 'text-[#F3F7FC]/75 hover:text-[#F3F7FC]'
              }`}
            >
              NIR Camera
            </button>
            <button
              onClick={() => setViewMode('rgb_enhanced')}
              className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                viewMode === 'rgb_enhanced'
                  ? 'bg-[#20C997] text-[#07111F] font-semibold'
                  : 'text-[#F3F7FC]/75 hover:text-[#F3F7FC]'
              }`}
            >
              RGB Enhanced View
            </button>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            className="hidden"
            onChange={handleFileChange}
          />
          <button
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#102338] hover:bg-[#17324f] border border-[#00D4FF]/30 text-xs font-medium text-[#F3F7FC] transition"
          >
            <Upload className="w-3.5 h-3.5 text-[#00D4FF]" />
            Upload Image
          </button>

          {cameras.length > 0 && (
            <select
              value={selectedCameraId}
              onChange={(e) => setSelectedCameraId(e.target.value)}
              disabled={cameraActive}
              title="Select Camera (e.g., External NIR Camera)"
              className="px-2.5 py-1.5 rounded-lg bg-[#102338] border border-[#00D4FF]/25 text-xs text-[#F3F7FC] max-w-[180px]"
            >
              {cameras.map((cam, idx) => (
                <option key={cam.deviceId || idx} value={cam.deviceId}>
                  {cam.label || `Camera ${idx + 1}`}
                </option>
              ))}
            </select>
          )}

          {!cameraActive ? (
            <button
              onClick={startCamera}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#102338] hover:bg-[#17324f] border border-[#268FFF]/35 text-xs font-medium text-[#F3F7FC] transition"
            >
              <Camera className="w-3.5 h-3.5 text-[#268FFF]" />
              Live Camera
            </button>
          ) : (
            <>
              {viewMode === 'nir_camera' && (
                <button
                  onClick={captureFromCamera}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#268FFF] text-[#F3F7FC] text-xs font-semibold transition"
                >
                  <Camera className="w-3.5 h-3.5" />
                  Capture NIR & Analyze
                </button>
              )}
              <button
                onClick={stopCamera}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#102338] border border-red-400/40 text-xs text-red-300 transition"
              >
                Close Cam
              </button>
            </>
          )}

          {isAnalyzing ? (
            <button
              onClick={onStopAnalysis}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#F5B942]/20 border border-[#F5B942] text-xs font-semibold text-[#F5B942]"
            >
              <Square className="w-3.5 h-3.5" />
              Stop Analysis
            </button>
          ) : (
            pendingBlob && (
              <button
                onClick={() => onAnalyzeBlob(pendingBlob, pendingName)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-gradient-to-r from-[#00D4FF] to-[#268FFF] text-[#07111F] text-xs font-semibold shadow-cyanGlow"
              >
                <Play className="w-3.5 h-3.5" />
                Start Analysis
              </button>
            )
          )}
          {(originalSrc || scanResult) && (
            <button
              onClick={() => {
                setPendingPreviewUrl('');
                setPendingBlob(null);
                setLiveEnhancedUrl('');
                setShowProbMap(false);
                setZoom(1);
                setPan({ x: 0, y: 0 });
                onClearScan?.();
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#102338] hover:bg-[#17324f] border border-red-400/35 text-xs text-red-300 transition"
            >
              Clear
            </button>
          )}
        </div>

        {/* Zoom / Pan / Compare */}
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => setZoom((z) => Math.min(3, +(z + 0.25).toFixed(2)))}
            title="Zoom In"
            className="p-1.5 rounded-lg bg-[#102338] border border-[#00D4FF]/20 hover:border-[#00D4FF] text-[#F3F7FC]"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => setZoom((z) => Math.max(1, +(z - 0.25).toFixed(2)))}
            title="Zoom Out"
            className="p-1.5 rounded-lg bg-[#102338] border border-[#00D4FF]/20 hover:border-[#00D4FF] text-[#F3F7FC]"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            title="Reset View"
            className="p-1.5 rounded-lg bg-[#102338] border border-[#00D4FF]/20 hover:border-[#00D4FF] text-[#F3F7FC]"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => setCompareMode((v) => !v)}
            className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-xs font-mono transition ${
              compareMode
                ? 'bg-[#00D4FF]/20 border-[#00D4FF] text-[#00D4FF]'
                : 'bg-[#102338] border-[#00D4FF]/20 text-[#F3F7FC]/75'
            }`}
          >
            <SplitSquareHorizontal className="w-3.5 h-3.5" />
            Compare
          </button>
        </div>
      </div>

      {/* Overlay Layer Toggles */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1 text-[#F3F7FC]/55 font-mono">
            <Layers className="w-3.5 h-3.5 text-[#00D4FF]" /> Layers:
          </span>
          {[
            { label: 'AI Overlay', active: showOverlay, toggle: () => setShowOverlay((v) => !v) },
            { label: 'Prob. Map', active: showProbMap, toggle: () => setShowProbMap((v) => !v) },
            { label: 'Seg. Mask', active: showMask, toggle: () => setShowMask((v) => !v) },
            { label: 'Centerlines', active: showCenterlines, toggle: () => setShowCenterlines((v) => !v) },
            { label: 'Vein Labels', active: showLabels, toggle: () => setShowLabels((v) => !v) },
          ].map((l) => (
            <button
              key={l.label}
              onClick={l.toggle}
              className={`px-2.5 py-1 rounded-md text-[11px] font-mono border transition ${
                l.active
                  ? 'bg-[#00D4FF]/15 border-[#00D4FF]/50 text-[#00D4FF]'
                  : 'bg-[#0B1929] border-[#00D4FF]/15 text-[#F3F7FC]/50'
              }`}
            >
              {l.label}
            </button>
          ))}
        </div>

        {samples.length > 0 && (
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] font-mono text-[#F3F7FC]/55">CUBITAL Samples:</span>
            {samples.map((s) => (
              <button
                key={s.id}
                onClick={() => onLoadSample(s)}
                className="px-2 py-1 rounded bg-[#102338] hover:bg-[#17324f] border border-[#20C997]/35 text-[11px] font-mono text-[#20C997] transition"
              >
                {s.id}
              </button>
            ))}
          </div>
        )}
      </div>

      {cameraError && (
        <div className="p-2.5 rounded-lg bg-[#F5B942]/10 border border-[#F5B942]/40 text-xs text-[#F5B942]">
          {cameraError}
        </div>
      )}

      {/* Main Viewport */}
      <div
        className="relative w-full h-[430px] rounded-2xl overflow-hidden bg-[#07111F] border border-[#00D4FF]/25 select-none flex items-center justify-center"
        onMouseDown={(e) => {
          if (zoom <= 1) return;
          setDragging(true);
          setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
        }}
        onMouseMove={(e) => {
          if (!dragging) return;
          setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
        }}
        onMouseUp={() => setDragging(false)}
        onMouseLeave={() => setDragging(false)}
      >
        {viewMode === 'rgb_enhanced' ? (
          <div className="relative w-full h-full flex items-center justify-center">
            <video ref={videoRef} autoPlay playsInline className={cameraActive && !liveEnhancedUrl ? 'w-full h-full object-contain' : 'hidden'} />
            {liveEnhancedUrl ? (
              <img
                src={liveEnhancedUrl}
                alt="RGB Enhanced View (Green Channel + CLAHE)"
                className="w-full h-full object-contain"
                draggable={false}
              />
            ) : !cameraActive ? (
              <div className="text-center space-y-2 p-6 text-xs text-[#F3F7FC]/70">
                <div className="text-sm font-semibold text-[#20C997]">RGB Enhanced View</div>
                <p>Start Live Camera or Upload Image to view green-channel CLAHE + denoised contrast live.</p>
              </div>
            ) : null}
            <div className="absolute top-3 left-3 px-3 py-1 rounded-full bg-[#07111F]/90 border border-[#20C997]/60 text-[11px] font-mono text-[#20C997]">
              Contrast enhancement only. Not vein detection.
            </div>
          </div>
        ) : cameraActive ? (
          <div className="relative w-full h-full flex items-center justify-center">
            <video ref={videoRef} autoPlay playsInline className="w-full h-full object-contain" />
            {/* Forearm Guide Box + Real-Time AI Overlay (15%..85% X, 20%..80% Y) */}
            <div className="absolute inset-0 pointer-events-none">
              <div
                className="absolute border-2 border-dashed border-[#00D4FF] rounded-2xl bg-[#00D4FF]/5 shadow-[0_0_0_9999px_rgba(7,17,31,0.55)] overflow-hidden"
                style={{ left: '15%', top: '20%', width: '70%', height: '60%' }}
              >
                {liveResult?.gate_passed && liveResult?.candidates?.length > 0 && (
                  <svg viewBox="0 0 512 512" preserveAspectRatio="none" className="w-full h-full">
                    {liveResult.candidates.map((c) => {
                      const stroke = c.rank === 1 ? '#20C997' : '#00D4FF';
                      const branches = c.centerline_branches || [];
                      const anchor = c.anchor || c.centroid || [0, 0];
                      const labelPos = c.label_pos || [anchor[0] + 10, anchor[1] - 14];
                      return (
                        <g key={c.vein_id}>
                          {branches.map((branch, bIdx) => {
                            const ptsStr = branch.map((p) => `${p[0]},${p[1]}`).join(' ');
                            return ptsStr ? (
                              <polyline
                                key={bIdx}
                                points={ptsStr}
                                fill="none"
                                stroke={stroke}
                                strokeWidth="3"
                                strokeLinecap="round"
                              />
                            ) : null;
                          })}
                          <circle cx={anchor[0]} cy={anchor[1]} r="4" fill={stroke} />
                          <rect
                            x={labelPos[0]}
                            y={labelPos[1]}
                            width="68"
                            height="18"
                            rx="4"
                            fill="#07111F"
                            fillOpacity="0.90"
                            stroke={stroke}
                            strokeWidth="1"
                          />
                          <text
                            x={labelPos[0] + 6}
                            y={labelPos[1] + 13}
                            fill="#F3F7FC"
                            fontSize="11"
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {c.vein_id}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                )}
              </div>
              <div className="absolute top-3 left-1/2 -translate-x-1/2 px-3 py-1 rounded-full bg-[#07111F]/90 border border-[#00D4FF]/60 text-[11px] font-mono text-[#00D4FF] whitespace-nowrap">
                {liveResult?.processing_status === 'rejected_non_nir'
                  ? 'RGB Webcam Detected — 850–940nm NIR Camera Required for AI Detection'
                  : 'Forearm Guide Box — Real-Time NIR Vein Detection Active'}
              </div>
            </div>
          </div>
        ) : viewMode === 'nir_camera' && originalSrc ? (
          <div className="grid grid-cols-2 gap-3 w-full h-full p-3">
            <div className="relative rounded-xl overflow-hidden bg-[#0B1929] border border-[#00D4FF]/20 flex flex-col items-center justify-center p-2">
              <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-[#07111F]/90 border border-[#00D4FF]/40 text-[10px] font-mono text-[#00D4FF]">
                Raw NIR Frame (Grayscale Crop)
              </span>
              <img
                src={originalSrc}
                alt="Raw NIR Frame"
                className="w-full h-full object-contain rounded"
                draggable={false}
              />
            </div>
            <div className="relative rounded-xl overflow-hidden bg-[#0B1929] border border-[#20C997]/25 flex flex-col items-center justify-center p-2">
              <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-[#07111F]/90 border border-[#20C997]/40 text-[10px] font-mono text-[#20C997]">
                CUBITAL AI Result
              </span>
              <img
                src={overlaySrc || originalSrc}
                alt="CUBITAL AI Result"
                className="w-full h-full object-contain rounded"
                draggable={false}
              />
            </div>
          </div>
        ) : originalSrc ? (
          <div
            className="relative w-[420px] h-[420px] max-w-full max-h-full transition-transform duration-75"
            style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}
          >
            {/* Base Original Image */}
            <img
              src={originalSrc}
              alt="Forearm scan"
              className="w-full h-full object-contain rounded-lg"
              draggable={false}
            />

            {/* Overlay / Mask Image (with optional Before/After split) */}
            {showOverlay && overlaySrc && (
              <div
                className="absolute inset-0 overflow-hidden rounded-lg"
                style={compareMode ? { clipPath: `inset(0 ${100 - splitPct}% 0 0)` } : undefined}
              >
                <img
                  src={overlaySrc}
                  alt="AI Vein Segmentation Overlay"
                  className="w-full h-full object-contain"
                  draggable={false}
                />
              </div>
            )}

            {/* Interactive SVG Centerlines & Non-Overlapping Vein Labels (ONLY when gate passed) */}
            {showOverlay && scanResult?.gate_passed !== false && (showCenterlines || showLabels) && candidates.length > 0 && (
              <svg viewBox="0 0 512 512" className="absolute inset-0 w-full h-full pointer-events-none">
                {candidates.map((c) => {
                  const isSel = selectedVeinId === c.vein_id;
                  const stroke = c.rank === 1 ? '#20C997' : isSel ? '#00D4FF' : '#268FFF';
                  const branches = c.centerline_branches || (c.centerline ? [c.centerline] : []);
                  const anchor = c.anchor || c.centroid || [0, 0];
                  const labelPos = c.label_pos || [Math.min(420, anchor[0] + 10), Math.max(8, anchor[1] - 14)];
                  return (
                    <g key={c.vein_id}>
                      {showCenterlines &&
                        branches.map((branch, bIdx) => {
                          const ptsStr = branch.map((p) => `${p[0]},${p[1]}`).join(' ');
                          return ptsStr ? (
                            <polyline
                              key={bIdx}
                              points={ptsStr}
                              fill="none"
                              stroke={stroke}
                              strokeWidth={isSel ? 3.5 : 2.2}
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            />
                          ) : null;
                        })}
                      {showLabels && (
                        <g
                          className="pointer-events-auto cursor-pointer"
                          onClick={() => onSelectVein(c.vein_id)}
                        >
                          <circle
                            cx={anchor[0]}
                            cy={anchor[1]}
                            r={isSel ? 6 : 4}
                            fill={stroke}
                            stroke="#07111F"
                            strokeWidth="1.5"
                          />
                          <line
                            x1={anchor[0]}
                            y1={anchor[1]}
                            x2={labelPos[0]}
                            y2={labelPos[1] + 9}
                            stroke={stroke}
                            strokeWidth="1"
                          />
                          <rect
                            x={labelPos[0]}
                            y={labelPos[1]}
                            width="68"
                            height="18"
                            rx="4"
                            fill="#07111F"
                            fillOpacity="0.90"
                            stroke={stroke}
                            strokeWidth="1"
                          />
                          <text
                            x={labelPos[0] + 6}
                            y={labelPos[1] + 13}
                            fill="#F3F7FC"
                            fontSize="11"
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {c.vein_id}
                          </text>
                        </g>
                      )}
                    </g>
                  );
                })}
              </svg>
            )}
          </div>
        ) : (
          <div className="text-center space-y-3 p-6 max-w-md">
            <div className="w-12 h-12 rounded-2xl bg-[#102338] border border-[#00D4FF]/30 flex items-center justify-center mx-auto">
              <Sparkles className="w-6 h-6 text-[#00D4FF]" />
            </div>
            <div className="text-sm font-semibold text-[#F3F7FC]">
              {scanResult?.mode === 'demo'
                ? 'Demonstration Mode Active — Vector Preview Ready'
                : 'Acquire or Upload a Forearm Image'}
            </div>
            <p className="text-xs text-[#F3F7FC]/60 leading-relaxed">
              Upload a forearm image, capture from your camera, or click one of the{' '}
              <span className="text-[#20C997] font-mono">CUBITAL Samples</span> above to run live OpenCV CLAHE + U-Net segmentation.
            </p>
          </div>
        )}

        {/* Scanning Animation */}
        {isAnalyzing && (
          <div className="absolute inset-0 pointer-events-none bg-[#07111F]/35">
            <div className="w-full h-16 bg-gradient-to-b from-transparent via-[#00D4FF]/35 to-transparent border-b-2 border-[#00D4FF] animate-scan-sweep" />
            <div className="absolute bottom-4 left-1/2 -translate-x-1/2 px-4 py-1.5 rounded-full bg-[#07111F]/90 border border-[#00D4FF] text-xs font-mono text-[#00D4FF]">
              Running OpenCV CLAHE + CUBITAL Multi-Task U-Net...
            </div>
          </div>
        )}
      </div>

      {/* Failure / Unreliable Detection Banner */}
      {(scanResult?.gate_passed === false || scanResult?.detected_veins_count === 0) && (
        <div className="p-3 rounded-xl bg-[#102338] border border-[#F5B942]/45 text-xs text-[#F5B942] space-y-1">
          <div className="font-semibold">
            Reliable vein identification could not be established. Please capture a suitable NIR image.
          </div>
          {(scanResult.gate_failures || []).map((f, idx) => (
            <div key={idx} className="text-[#F3F7FC]/75">• {f}</div>
          ))}
        </div>
      )}

      {/* Before/After Slider Control */}
      {compareMode && originalSrc && (
        <div className="flex items-center gap-3 px-3 py-2 rounded-xl bg-[#0B1929] border border-[#00D4FF]/20 text-xs font-mono">
          <span className="text-[#F3F7FC]/70">Before / After Split:</span>
          <input
            type="range"
            min="0"
            max="100"
            value={splitPct}
            onChange={(e) => setSplitPct(Number(e.target.value))}
            className="flex-1 accent-[#00D4FF]"
          />
          <span className="text-[#00D4FF]">{splitPct}%</span>
        </div>
      )}
    </div>
  );
}
