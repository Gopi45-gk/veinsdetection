import React from 'react';
import { motion } from 'framer-motion';

export default function VeinLogo({ size = 36, showText = true }) {
  return (
    <div className="flex items-center gap-3 select-none">
      <motion.div
        initial={{ scale: 0.85, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        transition={{ duration: 0.5 }}
        className="relative flex items-center justify-center rounded-xl bg-[#0B1929] border border-[#00D4FF]/40 shadow-cyanGlow"
        style={{ width: size, height: size }}
      >
        <svg viewBox="0 0 40 40" className="w-4/5 h-4/5">
          <defs>
            <linearGradient id="vvGrad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor="#00D4FF" />
              <stop offset="100%" stopColor="#20C997" />
            </linearGradient>
          </defs>
          <path
            d="M8 10 C15 16, 18 23, 20 32 C22 23, 26 16, 32 10"
            fill="none"
            stroke="url(#vvGrad)"
            strokeWidth="2.6"
            strokeLinecap="round"
          />
          <path
            d="M14 22 C18 20, 22 20, 27 17"
            fill="none"
            stroke="#268FFF"
            strokeWidth="1.8"
            strokeLinecap="round"
          />
          <circle cx="20" cy="21" r="2.6" fill="#00D4FF" />
        </svg>
      </motion.div>
      {showText && (
        <div className="leading-tight">
          <div className="text-sm font-bold tracking-wider text-[#F3F7FC]">
            VEINVISION <span className="text-[#00D4FF]">AI</span>
          </div>
          <div className="text-[10px] font-mono uppercase tracking-widest text-[#00D4FF]/70">
            Vascular Intelligence
          </div>
        </div>
      )}
    </div>
  );
}
