import React from 'react';
import { Award, AlertTriangle, Info, CheckCircle2 } from 'lucide-react';

export default function CandidateComparison({
  candidates = [],
  selectedVeinId,
  onSelectVein,
  scoringMethodology,
  rankingDisabled = false,
  gatePassed = true,
}) {
  if (!gatePassed || rankingDisabled) {
    return (
      <div className="p-5 rounded-xl bg-[#102338] border border-[#F5B942]/35 text-xs text-[#F5B942] space-y-1">
        <div className="font-semibold text-sm flex items-center gap-2">
          <AlertTriangle className="w-4 h-4" />
          Reliable vein identification could not be established. Please capture a suitable NIR image.
        </div>
      </div>
    );
  }

  if (!candidates.length) {
    return (
      <div className="p-6 rounded-xl bg-[#102338] border border-[#00D4FF]/15 text-center text-sm text-[#F3F7FC]/60">
        No vein candidates detected yet. Run an analysis or select a CUBITAL NIR sample to compare candidates.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-[#F3F7FC]">AI Candidate Comparison & Ranking</h3>
          <p className="text-xs text-[#F3F7FC]/60">
            Click any candidate to highlight it in the 2D overlay and 3D vascular viewer.
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#F5B942]/10 border border-[#F5B942]/30 text-[11px] font-mono text-[#F5B942]">
          <AlertTriangle className="w-3.5 h-3.5" />
          Image-based rank only · Not clinical suitability
        </span>
      </div>

      {/* Candidate Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {candidates.map((c) => {
          const isTop = c.rank === 1;
          const isSelected = selectedVeinId === c.vein_id;
          return (
            <button
              key={c.vein_id}
              onClick={() => onSelectVein(c.vein_id)}
              className={`text-left p-4 rounded-xl border transition-all ${
                isSelected
                  ? 'bg-[#102338] border-[#00D4FF] shadow-cyanGlow'
                  : isTop
                  ? 'bg-[#102338]/90 border-[#20C997]/50 hover:border-[#20C997]'
                  : 'bg-[#0B1929] border-[#00D4FF]/15 hover:border-[#00D4FF]/40'
              }`}
            >
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2">
                  <span
                    className={`px-2 py-0.5 rounded font-mono text-xs font-bold ${
                      isTop
                        ? 'bg-[#20C997]/20 text-[#20C997] border border-[#20C997]/40'
                        : 'bg-[#00D4FF]/15 text-[#00D4FF] border border-[#00D4FF]/30'
                    }`}
                  >
                    {c.vein_id}
                  </span>
                  <span className="text-xs font-mono text-[#F3F7FC]/70">Rank #{c.rank}</span>
                </div>
                {isTop && (
                  <span className="inline-flex items-center gap-1 text-[11px] font-mono text-[#20C997]">
                    <Award className="w-3.5 h-3.5" /> Most visible vein candidate
                  </span>
                )}
              </div>

              <div className="flex items-baseline gap-1.5 mb-3">
                <span className="text-2xl font-bold font-mono text-[#F3F7FC]">{c.assessment_score}</span>
                <span className="text-xs text-[#F3F7FC]/50">/ 100 index</span>
              </div>

              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <span className="text-[#F3F7FC]/60">Seg. Confidence</span>
                  <span className="font-mono text-[#00D4FF]">{c.segmentation_confidence}%</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#F3F7FC]/60">Apparent Width</span>
                  <span className="font-mono text-[#F3F7FC]">{c.apparent_width_px} px</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#F3F7FC]/60">Visible Continuity</span>
                  <span className="font-mono text-[#20C997]">{c.visible_continuity}%</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#F3F7FC]/60">Visibility Score</span>
                  <span className="font-mono text-[#F3F7FC]">{c.visibility_score}%</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#F3F7FC]/60">Local Contrast / Branches</span>
                  <span className="font-mono text-[#F3F7FC]">
                    {c.local_contrast ?? '—'} · {c.branch_count ?? 1} br
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#F3F7FC]/60">Image Quality</span>
                  <span className="font-mono text-[#F3F7FC]">{c.image_quality}/100</span>
                </div>
              </div>

              {c.assessment_category && (
                <div className="mt-2.5 px-2.5 py-1.5 rounded-lg bg-[#07111F]/80 border border-[#00D4FF]/20 text-[11px]">
                  <div className="font-mono text-[#00D4FF]">{c.assessment_category}</div>
                  <div className="text-[#F3F7FC]/80 mt-0.5">{c.assessment_statement}</div>
                </div>
              )}

              <p className="mt-2.5 pt-2 border-t border-[#00D4FF]/10 text-[11px] text-[#F3F7FC]/70 leading-relaxed">
                {c.rationale}
              </p>

              {c.low_confidence_flag && (
                <div className="mt-2 flex items-center gap-1 text-[10px] font-mono text-[#F5B942]">
                  <AlertTriangle className="w-3 h-3" /> Low confidence / quality flag
                </div>
              )}
            </button>
          );
        })}
      </div>

      {/* Documented Scoring Method */}
      {scoringMethodology && (
        <div className="p-3 rounded-xl bg-[#0B1929] border border-[#00D4FF]/15 flex items-start gap-2.5 text-xs text-[#F3F7FC]/75">
          <Info className="w-4 h-4 text-[#00D4FF] shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold text-[#F3F7FC]">Documented Scoring Method: </span>
            {scoringMethodology}
          </div>
        </div>
      )}
    </div>
  );
}
