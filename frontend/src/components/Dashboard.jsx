import React, { useState, useEffect, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  LayoutDashboard,
  ScanLine,
  Box,
  BrainCircuit,
  History,
  Users,
  FileText,
  Settings,
  Download,
  AlertTriangle,
  CheckCircle2,
  ShieldAlert,
  Menu,
  X,
  ArrowLeft,
} from 'lucide-react';
import VeinLogo from './VeinLogo';
import ImageWorkspace from './ImageWorkspace';
import Forearm3DCanvas from './Forearm3DCanvas';
import CandidateComparison from './CandidateComparison';
import AnalyticsPanel from './AnalyticsPanel';
import EvaluationPanel from './EvaluationPanel';
import { ANONYMIZED_PATIENT_RECORDS } from '../data/demoData';
import {
  analyzeVeinImage,
  fetchSampleImages,
  fetchScanHistory,
  fetchScanResult,
  downloadPdfReport,
} from '../api/veinApi';

const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'detection', label: 'Live Vein Detection', icon: ScanLine },
  { id: 'mapping', label: 'Vascular Mapping', icon: Box },
  { id: 'assessment', label: 'AI Assessment', icon: BrainCircuit },
  { id: 'history', label: 'Scan History', icon: History },
  { id: 'patients', label: 'Patient Records', icon: Users },
  { id: 'reports', label: 'Reports', icon: FileText },
  { id: 'settings', label: 'Settings', icon: Settings },
];

const PIPELINE_STEPS = [
  '1. Acquire Image',
  '2. Validate Quality',
  '3. OpenCV CLAHE',
  '4. U-Net Segmentation',
  '5. Extract Candidates',
  '6. Measure Features',
  '7. Score & Rank',
  '8. Report Ready',
];

export default function Dashboard({ backendStatus, onBackToLanding }) {
  const [activeNav, setActiveNav] = useState('overview');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [scanResult, setScanResult] = useState(null);
  const [scanHistory, setScanHistory] = useState([]);
  const [samples, setSamples] = useState([]);
  const [selectedVeinId, setSelectedVeinId] = useState('');
  const [view3DMode, setView3DMode] = useState('surface'); // 'surface' | 'internal' | 'candidate'

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [activeStepIdx, setActiveStepIdx] = useState(7);
  const [toast, setToast] = useState(null);
  const [autoPdfOnComplete, setAutoPdfOnComplete] = useState(false);
  const [showSafetyBanner, setShowSafetyBanner] = useState(true);
  const cancelRef = useRef(false);

  const showToast = (type, message) => {
    setToast({ type, message });
    setTimeout(() => setToast(null), 4200);
  };

  useEffect(() => {
    if (backendStatus.online) {
      fetchSampleImages()
        .then(setSamples)
        .catch(() => {});
      fetchScanHistory()
        .then(setScanHistory)
        .catch(() => {});
    }
  }, [backendStatus.online]);

  const handleAnalyzeBlob = async (blob, filename, options = {}) => {
    cancelRef.current = false;
    setIsAnalyzing(true);
    setActiveStepIdx(0);

    const stepTimer = setInterval(() => {
      setActiveStepIdx((prev) => (prev < 6 ? prev + 1 : prev));
    }, 240);

    try {
      if (!backendStatus.online) {
        showToast('error', 'Backend AI engine is offline. Cannot run vein detection without the trained model.');
        return;
      }

      const result = await analyzeVeinImage(blob, filename, options);
      if (cancelRef.current) return;
      setScanResult(result);
      setSelectedVeinId(result.candidates?.[0]?.vein_id || 'V1');
      setActiveStepIdx(7);
      showToast(
        'success',
        `Analysis complete: ${result.detected_veins_count} vein candidate(s) detected in ${result.inference_time_ms} ms.`
      );
      fetchScanHistory().then(setScanHistory).catch(() => {});
      if (autoPdfOnComplete) {
        downloadPdfReport(result);
      }
    } catch (err) {
      if (!cancelRef.current) {
        showToast('error', err.message || 'Failed to analyze image.');
      }
    } finally {
      clearInterval(stepTimer);
      setIsAnalyzing(false);
    }
  };

  const handleStopAnalysis = () => {
    cancelRef.current = true;
    setIsAnalyzing(false);
    showToast('info', 'Analysis cancelled by operator.');
  };

  const handleLoadSample = async (sample) => {
    try {
      const res = await fetch(sample.data_url);
      const blob = await res.blob();
      await handleAnalyzeBlob(blob, sample.id);
    } catch {
      showToast('error', 'Could not load CUBITAL sample image.');
    }
  };

  const handleSelectHistoryScan = async (scanId) => {
    try {
      const full = await fetchScanResult(scanId);
      setScanResult(full);
      setSelectedVeinId(full.candidates?.[0]?.vein_id || 'V1');
      setActiveNav('overview');
      showToast('success', `Loaded scan ${scanId}`);
    } catch {
      showToast('error', `Could not load scan ${scanId}`);
    }
  };

  const selectedCandidate =
    (scanResult?.candidates || []).find((c) => c.vein_id === selectedVeinId) ||
    scanResult?.candidates?.[0];

  return (
    <div className="min-h-screen bg-[#07111F] text-[#F3F7FC] flex flex-col">
      {/* Top Workstation Header */}
      <header className="sticky top-0 z-30 bg-[#0B1929]/95 backdrop-blur-md border-b border-[#00D4FF]/20 px-4 py-2.5 flex items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            onClick={() => setMobileNavOpen((v) => !v)}
            className="lg:hidden p-2 rounded-lg bg-[#102338] border border-[#00D4FF]/20"
          >
            {mobileNavOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
          </button>
          <VeinLogo size={32} />
          <button
            onClick={onBackToLanding}
            className="hidden sm:inline-flex items-center gap-1 ml-2 px-2.5 py-1 rounded-lg bg-[#102338] hover:bg-[#17324f] border border-[#00D4FF]/20 text-[11px] font-mono text-[#F3F7FC]/75"
          >
            <ArrowLeft className="w-3 h-3" /> Landing
          </button>
        </div>

        <div className="flex items-center gap-2.5">
          {scanResult?.mode === 'demo' ? (
            <span className="px-3 py-1 rounded-full bg-[#F5B942]/15 border border-[#F5B942]/45 text-[11px] font-mono text-[#F5B942]">
              DEMONSTRATION MODE (Sample Data)
            </span>
          ) : (
            <span className="px-3 py-1 rounded-full bg-[#20C997]/15 border border-[#20C997]/45 text-[11px] font-mono text-[#20C997]">
              LIVE CUBITAL AI · {scanResult?.scan_id}
            </span>
          )}

          <button
            onClick={() => downloadPdfReport(scanResult)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#102338] hover:bg-[#17324f] border border-[#00D4FF]/35 text-xs font-medium text-[#00D4FF] transition"
          >
            <Download className="w-3.5 h-3.5" />
            Export PDF
          </button>
        </div>
      </header>

      {/* Clinical Safety Banner */}
      {showSafetyBanner && (
        <div className="bg-[#F5B942]/10 border-b border-[#F5B942]/30 px-4 py-2 flex items-center justify-between gap-3 text-xs text-[#F5B942]">
          <div className="flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 shrink-0" />
            <span>
              <strong>Clinical Decision-Support Prototype:</strong> Does not measure vessel depth or blood flow, and does not declare clinical suitability or cannulation safety. Verify all outputs with a qualified healthcare professional.
            </span>
          </div>
          <button
            onClick={() => setShowSafetyBanner(false)}
            className="text-[11px] font-mono underline shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Toast Notification */}
      <AnimatePresence>
        {toast && (
          <motion.div
            initial={{ opacity: 0, y: -12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -12 }}
            className={`fixed top-16 right-4 z-50 px-4 py-2.5 rounded-xl border shadow-card flex items-center gap-2 text-xs font-medium ${
              toast.type === 'success'
                ? 'bg-[#0B1929] border-[#20C997] text-[#20C997]'
                : toast.type === 'error'
                ? 'bg-[#0B1929] border-red-400 text-red-300'
                : 'bg-[#0B1929] border-[#F5B942] text-[#F5B942]'
            }`}
          >
            {toast.type === 'success' ? (
              <CheckCircle2 className="w-4 h-4" />
            ) : (
              <AlertTriangle className="w-4 h-4" />
            )}
            {toast.message}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Three-Column Workstation Layout */}
      <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-4 p-4 max-w-[1680px] w-full mx-auto">
        {/* LEFT SIDEBAR */}
        <aside
          className={`${
            mobileNavOpen ? 'block' : 'hidden'
          } lg:block lg:col-span-2 space-y-1.5 bg-[#0B1929] border border-[#00D4FF]/15 rounded-2xl p-3 h-fit`}
        >
          <div className="px-2.5 py-1 text-[10px] font-mono uppercase tracking-widest text-[#F3F7FC]/45">
            Workstation
          </div>
          {NAV_ITEMS.map((item) => {
            const active = activeNav === item.id;
            return (
              <button
                key={item.id}
                onClick={() => {
                  setActiveNav(item.id);
                  setMobileNavOpen(false);
                }}
                className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-xl text-xs font-medium transition ${
                  active
                    ? 'bg-gradient-to-r from-[#00D4FF]/20 to-[#268FFF]/10 border border-[#00D4FF]/45 text-[#00D4FF]'
                    : 'text-[#F3F7FC]/75 hover:bg-[#102338] hover:text-[#F3F7FC] border border-transparent'
                }`}
              >
                <item.icon className="w-4 h-4 shrink-0" />
                {item.label}
              </button>
            );
          })}

          {/* Pipeline Tracker */}
          <div className="mt-4 pt-3 border-t border-[#00D4FF]/15 px-1 space-y-1.5">
            <div className="text-[10px] font-mono uppercase tracking-wider text-[#00D4FF]">
              AI Pipeline Status
            </div>
            {PIPELINE_STEPS.map((step, idx) => {
              const done = idx <= activeStepIdx;
              return (
                <div
                  key={step}
                  className={`text-[11px] font-mono flex items-center gap-1.5 ${
                    done ? 'text-[#20C997]' : 'text-[#F3F7FC]/35'
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      done ? 'bg-[#20C997]' : 'bg-[#1a3554]'
                    }`}
                  />
                  {step}
                </div>
              );
            })}
          </div>
        </aside>

        {/* CENTRAL WORKSPACE */}
        <main className="lg:col-span-7 space-y-4 min-w-0">
          {(activeNav === 'overview' || activeNav === 'detection') && (
            <>
              <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20">
                <div className="flex items-center justify-between mb-3">
                  <div>
                    <h2 className="text-sm font-semibold text-[#F3F7FC]">
                      Live Acquisition & Segmentation Workspace
                    </h2>
                    <p className="text-xs text-[#F3F7FC]/55">
                      OpenCV CLAHE preprocessing + CUBITAL Multi-Task U-Net inference
                    </p>
                  </div>
                  <span className="text-xs font-mono text-[#00D4FF]">512×512 ROI</span>
                </div>
                <ImageWorkspace
                  scanResult={scanResult}
                  samples={samples}
                  isAnalyzing={isAnalyzing}
                  selectedVeinId={selectedVeinId}
                  onSelectVein={setSelectedVeinId}
                  onAnalyzeBlob={handleAnalyzeBlob}
                  onLiveFrameResult={(res) => {
                    setScanResult(res);
                    if (res?.candidates?.length && !selectedVeinId) {
                      setSelectedVeinId(res.candidates[0].vein_id);
                    }
                  }}
                  onStopAnalysis={handleStopAnalysis}
                  onLoadSample={handleLoadSample}
                  onClearScan={() => {
                    setScanResult(null);
                    setSelectedVeinId('');
                  }}
                />
              </div>

              {activeNav === 'overview' && (
                <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20">
                  <CandidateComparison
                    candidates={scanResult?.candidates}
                    selectedVeinId={selectedVeinId}
                    onSelectVein={setSelectedVeinId}
                    scoringMethodology={scanResult?.scoring_methodology}
                    rankingDisabled={scanResult?.ranking_disabled}
                    gatePassed={scanResult?.gate_passed !== false}
                  />
                </div>
              )}
            </>
          )}

          {activeNav === 'mapping' && (
            <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-sm font-semibold text-[#F3F7FC]">
                    Interactive 3D Vascular Anatomy Viewer
                  </h2>
                  <p className="text-xs text-[#F3F7FC]/60">
                    Switch visualization modes and select candidates ({selectedVeinId} highlighted).
                  </p>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {[
                    { id: 'surface', label: 'A. Surface Vein View' },
                    { id: 'internal', label: 'B. Internal Vessel View' },
                    { id: 'candidate', label: 'C. AI Candidate Highlight' },
                  ].map((m) => (
                    <button
                      key={m.id}
                      onClick={() => setView3DMode(m.id)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-mono border transition ${
                        view3DMode === m.id
                          ? 'bg-[#00D4FF]/20 border-[#00D4FF] text-[#00D4FF]'
                          : 'bg-[#102338] border-[#00D4FF]/20 text-[#F3F7FC]/75'
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
              </div>

              <Forearm3DCanvas
                mode={view3DMode}
                selectedVeinId={selectedVeinId}
                scanning
                heightClass="h-[480px]"
              />
            </div>
          )}

          {activeNav === 'assessment' && (
            <div className="space-y-4">
              <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20">
                <CandidateComparison
                  candidates={scanResult?.candidates}
                  selectedVeinId={selectedVeinId}
                  onSelectVein={setSelectedVeinId}
                  scoringMethodology={scanResult?.scoring_methodology}
                  rankingDisabled={scanResult?.ranking_disabled}
                  gatePassed={scanResult?.gate_passed !== false}
                />
              </div>
              <AnalyticsPanel scanResult={scanResult} scanHistory={scanHistory} />
              <EvaluationPanel backendOnline={backendStatus.online} />
            </div>
          )}

          {activeNav === 'history' && (
            <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20 space-y-3">
              <h2 className="text-sm font-semibold text-[#F3F7FC]">Scan History</h2>
              {scanHistory.length === 0 ? (
                <p className="text-xs text-[#F3F7FC]/60 py-6 text-center">
                  No live scans recorded in this session yet. Analyze an uploaded image or CUBITAL sample to populate scan history.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-[#00D4FF]/20 text-[#00D4FF] font-mono">
                      <tr>
                        <th className="py-2 pr-3">Scan ID</th>
                        <th className="py-2 pr-3">Timestamp</th>
                        <th className="py-2 pr-3">Image Ref</th>
                        <th className="py-2 pr-3">Veins</th>
                        <th className="py-2 pr-3">Status</th>
                        <th className="py-2 text-right">Actions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#00D4FF]/10">
                      {scanHistory.map((s) => (
                        <tr key={s.scan_id} className="hover:bg-[#102338]/60">
                          <td className="py-2.5 pr-3 font-mono text-[#00D4FF]">{s.scan_id}</td>
                          <td className="py-2.5 pr-3 text-[#F3F7FC]/75">
                            {new Date(s.created_at).toLocaleString()}
                          </td>
                          <td className="py-2.5 pr-3 font-mono">{s.image_reference}</td>
                          <td className="py-2.5 pr-3">{s.detected_veins_count}</td>
                          <td className="py-2.5 pr-3 text-[#20C997]">{s.processing_status}</td>
                          <td className="py-2.5 text-right space-x-2">
                            <button
                              onClick={() => handleSelectHistoryScan(s.scan_id)}
                              className="px-2.5 py-1 rounded bg-[#102338] border border-[#00D4FF]/30 text-[#00D4FF]"
                            >
                              Open
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {activeNav === 'patients' && (
            <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-[#F3F7FC]">
                  Anonymized Session Records
                </h2>
                <span className="text-[11px] font-mono text-[#20C997]">
                  PII Stripped · Privacy-Preserving
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#00D4FF]/20 text-[#00D4FF] font-mono">
                    <tr>
                      <th className="py-2 pr-3">Record ID</th>
                      <th className="py-2 pr-3">Date</th>
                      <th className="py-2 pr-3">Region</th>
                      <th className="py-2 pr-3">Illumination</th>
                      <th className="py-2 pr-3">Avg Quality</th>
                      <th className="py-2">Review Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#00D4FF]/10">
                    {ANONYMIZED_PATIENT_RECORDS.map((r) => (
                      <tr key={r.record_id}>
                        <td className="py-2.5 pr-3 font-mono text-[#00D4FF]">{r.record_id}</td>
                        <td className="py-2.5 pr-3">{r.session_date}</td>
                        <td className="py-2.5 pr-3">{r.region}</td>
                        <td className="py-2.5 pr-3 font-mono">{r.lighting}</td>
                        <td className="py-2.5 pr-3 font-mono">{r.avg_quality}/100</td>
                        <td className="py-2.5 text-[#20C997]">{r.status}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {activeNav === 'reports' && (
            <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-sm font-semibold text-[#F3F7FC]">Assessment Report Export</h2>
                  <p className="text-xs text-[#F3F7FC]/60">
                    Generates a PDF with original & segmented imagery, extracted features, rankings, and clinical disclaimer.
                  </p>
                </div>
                <button
                  onClick={() => downloadPdfReport(scanResult)}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-gradient-to-r from-[#00D4FF] to-[#268FFF] text-[#07111F] text-xs font-semibold shadow-cyanGlow"
                >
                  <Download className="w-4 h-4" />
                  Download Current PDF
                </button>
              </div>
              <AnalyticsPanel scanResult={scanResult} scanHistory={scanHistory} />
            </div>
          )}

          {activeNav === 'settings' && (
            <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20 space-y-4">
              <h2 className="text-sm font-semibold text-[#F3F7FC]">Workstation Settings</h2>
              <div className="space-y-3 text-xs">
                <div className="flex items-center justify-between p-3 rounded-xl bg-[#102338] border border-[#00D4FF]/15">
                  <div>
                    <div className="font-medium text-[#F3F7FC]">Backend Inference Engine</div>
                    <div className="text-[#F3F7FC]/60">
                      FastAPI + CUBITAL Multi-Task U-Net (`http://127.0.0.1:8000`)
                    </div>
                  </div>
                  <span
                    className={`font-mono ${
                      backendStatus.online ? 'text-[#20C997]' : 'text-[#F5B942]'
                    }`}
                  >
                    {backendStatus.online ? 'Connected' : 'Offline (Demo Fallback)'}
                  </span>
                </div>

                <label className="flex items-center justify-between p-3 rounded-xl bg-[#102338] border border-[#00D4FF]/15 cursor-pointer">
                  <div>
                    <div className="font-medium text-[#F3F7FC]">Auto-Export PDF After Analysis</div>
                    <div className="text-[#F3F7FC]/60">
                      Automatically download assessment PDF when a live scan completes.
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={autoPdfOnComplete}
                    onChange={(e) => setAutoPdfOnComplete(e.target.checked)}
                    className="accent-[#00D4FF] w-4 h-4"
                  />
                </label>
              </div>
            </div>
          )}
        </main>

        {/* RIGHT ANALYSIS PANEL */}
        <aside className="lg:col-span-3 space-y-3">
          <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-mono uppercase tracking-wider text-[#00D4FF]">
                Analysis Summary
              </h3>
              <span className="text-[11px] font-mono text-[#20C997]">
                {isAnalyzing ? 'PROCESSING' : scanResult?.processing_status?.toUpperCase()}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div className="p-3 rounded-xl bg-[#102338] border border-[#00D4FF]/15">
                <div className="text-[11px] text-[#F3F7FC]/60">Detected Veins</div>
                <div className="text-xl font-bold font-mono text-[#F3F7FC]">
                  {scanResult?.detected_veins_count ?? '—'}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-[#102338] border border-[#00D4FF]/15">
                <div className="text-[11px] text-[#F3F7FC]/60">Model Confidence</div>
                <div className="text-xl font-bold font-mono text-[#00D4FF]">
                  {scanResult?.model_confidence != null ? `${scanResult.model_confidence}%` : '—'}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-[#102338] border border-[#00D4FF]/15">
                <div className="text-[11px] text-[#F3F7FC]/60">Image Quality</div>
                <div className="text-xl font-bold font-mono text-[#20C997]">
                  {scanResult?.image_quality?.image_quality_score ?? '—'}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-[#102338] border border-[#00D4FF]/15">
                <div className="text-[11px] text-[#F3F7FC]/60">Inference Time</div>
                <div className="text-xl font-bold font-mono text-[#F3F7FC]">
                  {scanResult?.inference_time_ms != null ? `${scanResult.inference_time_ms}ms` : '—'}
                </div>
              </div>
            </div>
          </div>

          {/* Candidate Ranking List */}
          <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20 space-y-2.5">
            <h3 className="text-xs font-mono uppercase tracking-wider text-[#00D4FF]">
              Candidate Ranking
            </h3>
            {scanResult?.ranking_disabled ? (
              <div className="p-2.5 rounded-xl bg-[#102338] border border-[#F5B942]/35 text-[11px] text-[#F5B942]">
                Reliable vein identification could not be established. Please capture a suitable NIR image.
              </div>
            ) : (scanResult?.candidates || []).length === 0 ? (
              <div className="text-xs text-[#F3F7FC]/55">No candidates ranked.</div>
            ) : (
              <div className="space-y-2">
                {(scanResult?.candidates || []).map((c) => {
                  const active = selectedVeinId === c.vein_id;
                  return (
                    <button
                      key={c.vein_id}
                      onClick={() => setSelectedVeinId(c.vein_id)}
                      className={`w-full flex items-center justify-between p-2.5 rounded-xl border text-xs transition ${
                        active
                          ? 'bg-[#102338] border-[#00D4FF] shadow-cyanGlow'
                          : 'bg-[#102338]/50 border-[#00D4FF]/15 hover:border-[#00D4FF]/40'
                      }`}
                    >
                      <div className="flex items-center gap-2">
                        <span
                          className={`px-1.5 py-0.5 rounded font-mono font-bold ${
                            c.rank === 1
                              ? 'bg-[#20C997]/20 text-[#20C997]'
                              : 'bg-[#00D4FF]/15 text-[#00D4FF]'
                          }`}
                        >
                          {c.vein_id}
                        </span>
                        <span className="text-[#F3F7FC]/80">Rank #{c.rank}</span>
                      </div>
                      <span className="font-mono font-semibold text-[#F3F7FC]">
                        {c.assessment_score}/100
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Selected Candidate Explainable Features */}
          {selectedCandidate && (
            <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20 space-y-2.5">
              <h3 className="text-xs font-mono uppercase tracking-wider text-[#00D4FF]">
                {selectedCandidate.vein_id} Feature Measurements
              </h3>
              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <span className="text-[#F3F7FC]/60">Segmentation Confidence</span>
                  <span className="font-mono text-[#00D4FF]">
                    {selectedCandidate.segmentation_confidence}%
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#F3F7FC]/60">Apparent Width</span>
                  <span className="font-mono">{selectedCandidate.apparent_width_px} px</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#F3F7FC]/60">Visible Continuity</span>
                  <span className="font-mono text-[#20C997]">
                    {selectedCandidate.visible_continuity}%
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#F3F7FC]/60">Visibility / Contrast</span>
                  <span className="font-mono">
                    {selectedCandidate.visibility_score}% ({selectedCandidate.local_contrast ?? '—'})
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#F3F7FC]/60">Visible Branches</span>
                  <span className="font-mono">{selectedCandidate.branch_count ?? 1}</span>
                </div>
              </div>
              {selectedCandidate.assessment_category && (
                <div className="p-2 rounded-lg bg-[#102338] border border-[#00D4FF]/20 text-[11px] space-y-0.5">
                  <div className="font-mono text-[#00D4FF]">{selectedCandidate.assessment_category}</div>
                  <div className="text-[#F3F7FC]/85">{selectedCandidate.assessment_statement}</div>
                </div>
              )}
              <div className="pt-2 border-t border-[#00D4FF]/15 text-[11px] text-[#F3F7FC]/75 leading-relaxed">
                {selectedCandidate.rationale}
              </div>
            </div>
          )}

          {/* Warnings */}
          {(scanResult?.warnings || []).length > 0 && (
            <div className="p-3.5 rounded-2xl bg-[#F5B942]/10 border border-[#F5B942]/35 space-y-1.5">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-[#F5B942]">
                <AlertTriangle className="w-4 h-4" /> Quality & Uncertainty Notices
              </div>
              {scanResult.warnings.map((w, i) => (
                <p key={i} className="text-[11px] text-[#F3F7FC]/80 leading-snug">
                  • {w}
                </p>
              ))}
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
