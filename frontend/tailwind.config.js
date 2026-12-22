/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        medical: {
          bg: '#07111F',
          secondary: '#0B1929',
          card: '#102338',
          cyan: '#00D4FF',
          blue: '#268FFF',
          green: '#20C997',
          amber: '#F5B942',
          white: '#F3F7FC',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
      boxShadow: {
        cyanGlow: '0 0 24px rgba(0, 212, 255, 0.22)',
        greenGlow: '0 0 20px rgba(32, 201, 151, 0.22)',
        card: '0 10px 30px rgba(2, 8, 18, 0.55)',
      },
    },
  },
  plugins: [],
};
