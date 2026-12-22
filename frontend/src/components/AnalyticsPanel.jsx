import React from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  AreaChart,
  Area,
  Legend,
} from 'recharts';
import { Activity, Clock, Gauge, Sparkles } from 'lucide-react';

export default function AnalyticsPanel({ scanResult, scanHistory = [] }) {
  const candidates = scanResult?.candidates || [];
  const quality = scanResult?.image_quality || {
    image_quality_score: 0,
    sharpness: 0,
    brightness: 0,
    contrast: 0,
  };

  const comparisonData = candidates.map((c) => ({
    name: c.vein_id,
    Score: c.assessment_score,
    Confidence: c.segmentation_confidence,
    Continuity: c.visible_continuity,
    Visibility: c.visibility_score,
  }));

  const timelineData =
    scanHistory.length > 0
      ? scanHistory
          .slice(0, 8)
          .reverse()
          .map((s, i) => ({
            label: s.scan_id.slice(-4) || `S${i + 1}`,
            Veins: s.detected_veins_count,
            Confidence: s.model_confidence,
            InferenceMs: s.inference_time_ms,
          }))
      : [
          {
            label: scanResult?.scan_id?.slice(-4) || 'NOW',
            Veins: scanResult?.detected_veins_count || 0,
            Confidence: scanResult?.model_confidence || 0,
            InferenceMs: scanResult?.inference_time_ms || 0,
          },
        ];

  return (
    <div className="space-y-4">
      {/* Top KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="p-3.5 rounded-xl bg-[#102338] border border-[#00D4FF]/20">
          <div className="flex items-center justify-between text-xs text-[#F3F7FC]/65 mb-1">
            <span>Image Quality</span>
            <Gauge className="w-4 h-4 text-[#00D4FF]" />
          </div>
          <div className="text-xl font-bold font-mono text-[#F3F7FC]">
            {quality.image_quality_score}/100
          </div>
          <div className="text-[11px] font-mono text-[#20C997] mt-1">
            Sharp {quality.sharpness}% · Contrast {quality.contrast}%
          </div>
        </div>

        <div className="p-3.5 rounded-xl bg-[#102338] border border-[#00D4FF]/20">
          <div className="flex items-center justify-between text-xs text-[#F3F7FC]/65 mb-1">
            <span>Inference Time</span>
            <Clock className="w-4 h-4 text-[#20C997]" />
          </div>
          <div className="text-xl font-bold font-mono text-[#F3F7FC]">
            {scanResult?.inference_time_ms ?? 0} ms
          </div>
          <div className="text-[11px] font-mono text-[#F3F7FC]/55 mt-1">
            Total Pipeline: {scanResult?.total_pipeline_ms ?? 0} ms
          </div>
        </div>

        <div className="p-3.5 rounded-xl bg-[#102338] border border-[#00D4FF]/20">
          <div className="flex items-center justify-between text-xs text-[#F3F7FC]/65 mb-1">
            <span>Mean Confidence</span>
            <Sparkles className="w-4 h-4 text-[#00D4FF]" />
          </div>
          <div className="text-xl font-bold font-mono text-[#00D4FF]">
            {scanResult?.model_confidence ?? 0}%
          </div>
          <div className="text-[11px] font-mono text-[#F3F7FC]/55 mt-1">
            CUBITAL U-Net Softmax
          </div>
        </div>

        <div className="p-3.5 rounded-xl bg-[#102338] border border-[#00D4FF]/20">
          <div className="flex items-center justify-between text-xs text-[#F3F7FC]/65 mb-1">
            <span>Detected Veins</span>
            <Activity className="w-4 h-4 text-[#268FFF]" />
          </div>
          <div className="text-xl font-bold font-mono text-[#F3F7FC]">
            {scanResult?.detected_veins_count ?? 0}
          </div>
          <div className="text-[11px] font-mono text-[#F3F7FC]/55 mt-1">
            ACF Angle: {scanResult?.antecubital_fossa?.angle_deg?.toFixed(1) ?? '0.0'}°
          </div>
        </div>
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="p-4 rounded-xl bg-[#102338] border border-[#00D4FF]/20">
          <h4 className="text-xs font-mono uppercase tracking-wider text-[#00D4FF] mb-3">
            Candidate Feature Comparison
          </h4>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1b3554" />
                <XAxis dataKey="name" stroke="#9bb3cc" fontSize={11} />
                <YAxis stroke="#9bb3cc" fontSize={11} domain={[0, 100]} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#07111F',
                    borderColor: '#00D4FF',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="Score" fill="#20C997" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Confidence" fill="#00D4FF" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Continuity" fill="#268FFF" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="p-4 rounded-xl bg-[#102338] border border-[#00D4FF]/20">
          <h4 className="text-xs font-mono uppercase tracking-wider text-[#00D4FF] mb-3">
            Scan Processing Timeline & Confidence
          </h4>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={timelineData}>
                <defs>
                  <linearGradient id="confArea" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#00D4FF" stopOpacity={0.45} />
                    <stop offset="95%" stopColor="#00D4FF" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1b3554" />
                <XAxis dataKey="label" stroke="#9bb3cc" fontSize={11} />
                <YAxis stroke="#9bb3cc" fontSize={11} domain={[0, 100]} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#07111F',
                    borderColor: '#00D4FF',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="Confidence"
                  stroke="#00D4FF"
                  fillOpacity={1}
                  fill="url(#confArea)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
