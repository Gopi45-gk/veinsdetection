import React from 'react';
import { motion } from 'framer-motion';
import { Activity, ArrowRight, Cpu, ShieldCheck, ScanLine } from 'lucide-react';
import VeinLogo from './VeinLogo';
import Forearm3DCanvas from './Forearm3DCanvas';

export default function LandingPage({ onLaunch, backendOnline }) {
  return (
    <div className="relative min-h-screen w-full overflow-hidden bg-[#07111F] text-[#F3F7FC] medical-grid-bg flex flex-col justify-between">
      {/* Ambient radial glows */}
      <div className="pointer-events-none absolute -top-32 -left-32 w-[520px] h-[520px] rounded-full bg-[#00D4FF]/10 blur-[130px]" />
      <div className="pointer-events-none absolute bottom-0 right-0 w-[480px] h-[480px] rounded-full bg-[#268FFF]/12 blur-[140px]" />

      {/* Top Bar */}
      <header className="relative z-10 max-w-7xl w-full mx-auto px-6 py-6 flex items-center justify-between">
        <VeinLogo size={40} />
        <div className="flex items-center gap-3">
          <span
            className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-mono border ${
              backendOnline
                ? 'bg-[#20C997]/10 border-[#20C997]/40 text-[#20C997]'
                : 'bg-[#F5B942]/10 border-[#F5B942]/40 text-[#F5B942]'
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                backendOnline ? 'bg-[#20C997] animate-pulse' : 'bg-[#F5B942]'
              }`}
            />
            {backendOnline ? 'CUBITAL AI Engine Online' : 'Demo Mode Ready'}
          </span>
        </div>
      </header>

      {/* Main Hero */}
      <main className="relative z-10 max-w-7xl w-full mx-auto px-6 py-6 grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
        <motion.div
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7 }}
          className="lg:col-span-6 space-y-6"
        >
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#102338] border border-[#00D4FF]/30 text-xs font-mono text-[#00D4FF]">
            <ScanLine className="w-3.5 h-3.5" />
            NIR + MULTI-TASK U-NET VASCULAR WORKSTATION
          </div>

          <h1 className="text-4xl sm:text-5xl font-extrabold tracking-tight leading-[1.1] text-[#F3F7FC]">
            SEE BEYOND THE SKIN.{' '}
            <span className="bg-gradient-to-r from-[#00D4FF] via-[#268FFF] to-[#20C997] bg-clip-text text-transparent">
              IDENTIFY WITH INTELLIGENCE.
            </span>
          </h1>

          <p className="text-base sm:text-lg text-[#F3F7FC]/75 max-w-xl leading-relaxed">
            AI-powered vascular visualization and intelligent vein candidate assessment. Segment superficial forearm veins, extract measurable image features, and review explainable candidate rankings.
          </p>

          <div className="flex flex-wrap items-center gap-4 pt-2">
            <motion.button
              whileHover={{ scale: 1.03 }}
              whileTap={{ scale: 0.98 }}
              onClick={onLaunch}
              className="group inline-flex items-center gap-3 px-7 py-3.5 rounded-xl bg-gradient-to-r from-[#00D4FF] to-[#268FFF] text-[#07111F] font-semibold text-sm tracking-wide shadow-cyanGlow hover:brightness-110 transition"
            >
              Launch Dashboard
              <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
            </motion.button>

            <div className="flex items-center gap-2 text-xs text-[#F3F7FC]/65 font-mono">
              <ShieldCheck className="w-4 h-4 text-[#20C997]" />
              Decision-Support Prototype · Clinician Verification Required
            </div>
          </div>

          {/* Key capabilities strip */}
          <div className="grid grid-cols-3 gap-3 pt-4">
            {[
              { icon: Cpu, label: 'CUBITAL U-Net', sub: 'Multi-Task Model' },
              { icon: Activity, label: 'OpenCV CLAHE', sub: 'NIR Enhancement' },
              { icon: ScanLine, label: 'Explainable AI', sub: 'Ranked Candidates' },
            ].map((item) => (
              <div
                key={item.label}
                className="p-3 rounded-xl bg-[#0B1929]/90 border border-[#00D4FF]/15"
              >
                <item.icon className="w-4 h-4 text-[#00D4FF] mb-1.5" />
                <div className="text-xs font-semibold text-[#F3F7FC]">{item.label}</div>
                <div className="text-[11px] text-[#F3F7FC]/55">{item.sub}</div>
              </div>
            ))}
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, scale: 0.96 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.8, delay: 0.15 }}
          className="lg:col-span-6 relative"
        >
          <div className="p-3 rounded-2xl bg-[#0B1929]/80 border border-[#00D4FF]/25 shadow-cyanGlow">
            <div className="flex items-center justify-between px-2 pb-2.5 text-xs font-mono text-[#F3F7FC]/70">
              <span>3D VASCULAR ANATOMY PREVIEW</span>
              <span className="text-[#00D4FF]">SURFACE + RBC FLOW</span>
            </div>
            <Forearm3DCanvas mode="surface" selectedVeinId="V1" scanning heightClass="h-[380px] sm:h-[430px]" />
          </div>
        </motion.div>
      </main>

      {/* Footer disclaimer */}
      <footer className="relative z-10 max-w-7xl w-full mx-auto px-6 py-4 border-t border-[#00D4FF]/10 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#F3F7FC]/50">
        <span>VEINVISION AI · Powered by CUBITAL Open-Source NIR Segmentation Research</span>
        <span>Not a standalone diagnostic device. Does not measure depth or blood flow.</span>
      </footer>
    </div>
  );
}
