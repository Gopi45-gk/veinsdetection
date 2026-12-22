import React, { useEffect, useState } from 'react';
import { CheckCircle2, Upload, BarChart3, AlertTriangle } from 'lucide-react';

export default function EvaluationPanel({ backendOnline }) {
  const [baseline, setBaseline] = useState(null);
  const [imageFile, setImageFile] = useState(null);
  const [maskFile, setMaskFile] = useState(null);
  const [pairResult, setPairResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!backendOnline) return;
    fetch('/api/evaluation')
      .then((r) => r.json())
      .then((data) => {
        if (data?.summary) setBaseline(data);
      })
      .catch(() => {});
  }, [backendOnline]);

  const handleRunPairEval = async () => {
    if (!imageFile || !maskFile) return;
    setLoading(true);
    setError('');
    try {
      const form = new FormData();
      form.append('image', imageFile);
      form.append('mask', maskFile);
      const res = await fetch('/api/vein/evaluate', { method: 'POST', body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Evaluation failed');
      }
      const data = await res.json();
      setPairResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20 space-y-3">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-[#F3F7FC] flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-[#00D4FF]" />
              Independent Model Evaluation (Dice · IoU · Precision · Recall)
            </h2>
            <p className="text-xs text-[#F3F7FC]/60">
              Read-only evaluation of CUBITAL U-Net (class 2 vein vs. binary ground-truth mask).
            </p>
          </div>
          <span className="px-2.5 py-1 rounded-full bg-[#20C997]/15 border border-[#20C997]/40 text-[11px] font-mono text-[#20C997]">
            Zero Training Leakage
          </span>
        </div>

        {baseline?.summary ? (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-1">
            {[
              { label: 'Dice Score', val: baseline.summary.dice_mean },
              { label: 'IoU (Jaccard)', val: baseline.summary.iou_mean },
              { label: 'Precision', val: baseline.summary.precision_mean },
              { label: 'Recall', val: baseline.summary.recall_mean },
            ].map((m) => (
              <div key={m.label} className="p-3 rounded-xl bg-[#102338] border border-[#00D4FF]/15">
                <div className="text-[11px] text-[#F3F7FC]/60">{m.label}</div>
                <div className="text-xl font-bold font-mono text-[#00D4FF]">{m.val}</div>
                <div className="text-[10px] font-mono text-[#F3F7FC]/50">
                  {baseline.summary.num_test_images} held-out sample(s)
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-xs text-[#F3F7FC]/60">
            Baseline `evaluation_results.json` not loaded (connect backend to view).
          </div>
        )}
      </div>

      {/* Pairwise Independent Test Evaluator */}
      <div className="p-4 rounded-2xl bg-[#0B1929] border border-[#00D4FF]/20 space-y-3">
        <h3 className="text-xs font-mono uppercase tracking-wider text-[#00D4FF]">
          Evaluate Custom Test Image + Ground-Truth Mask (e.g. U-DAVIS Pair)
        </h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
          <label className="p-3 rounded-xl bg-[#102338] border border-[#00D4FF]/20 cursor-pointer flex items-center justify-between">
            <span className="truncate">
              {imageFile ? imageFile.name : '1. Select NIR / Forearm Image'}
            </span>
            <Upload className="w-4 h-4 text-[#00D4FF] shrink-0" />
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => setImageFile(e.target.files?.[0] || null)}
            />
          </label>

          <label className="p-3 rounded-xl bg-[#102338] border border-[#00D4FF]/20 cursor-pointer flex items-center justify-between">
            <span className="truncate">
              {maskFile ? maskFile.name : '2. Select Ground-Truth Vein Mask'}
            </span>
            <Upload className="w-4 h-4 text-[#20C997] shrink-0" />
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => setMaskFile(e.target.files?.[0] || null)}
            />
          </label>
        </div>

        <button
          disabled={!imageFile || !maskFile || loading || !backendOnline}
          onClick={handleRunPairEval}
          className="px-4 py-2 rounded-xl bg-gradient-to-r from-[#00D4FF] to-[#268FFF] text-[#07111F] text-xs font-semibold disabled:opacity-40"
        >
          {loading ? 'Evaluating...' : 'Compute Dice / IoU / Precision / Recall'}
        </button>

        {error && (
          <div className="p-2.5 rounded-lg bg-red-500/10 border border-red-400/40 text-xs text-red-300 flex items-center gap-2">
            <AlertTriangle className="w-4 h-4" /> {error}
          </div>
        )}

        {pairResult && (
          <div className="space-y-3 pt-2">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              {Object.entries(pairResult.metrics).map(([k, v]) => (
                <div key={k} className="p-2.5 rounded-xl bg-[#102338] border border-[#20C997]/30">
                  <div className="text-[11px] uppercase font-mono text-[#F3F7FC]/60">{k}</div>
                  <div className="text-lg font-bold font-mono text-[#20C997]">{v}</div>
                </div>
              ))}
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div className="p-2 rounded-xl bg-[#07111F] border border-[#00D4FF]/20 text-center">
                <div className="text-[11px] font-mono text-[#00D4FF] mb-1.5">Predicted Vein Mask</div>
                <img src={pairResult.pred_mask_b64} alt="Predicted Mask" className="w-full max-h-52 object-contain mx-auto" />
              </div>
              <div className="p-2 rounded-xl bg-[#07111F] border border-[#20C997]/20 text-center">
                <div className="text-[11px] font-mono text-[#20C997] mb-1.5">Ground-Truth Mask</div>
                <img src={pairResult.gt_mask_b64} alt="Ground Truth Mask" className="w-full max-h-52 object-contain mx-auto" />
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
