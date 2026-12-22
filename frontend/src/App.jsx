import React, { useState, useEffect } from 'react';
import LandingPage from './components/LandingPage';
import Dashboard from './components/Dashboard';
import { checkBackendHealth } from './api/veinApi';

export default function App() {
  const [launched, setLaunched] = useState(false);
  const [backendStatus, setBackendStatus] = useState({ online: false, model_loaded: false });

  useEffect(() => {
    checkBackendHealth().then(setBackendStatus);
    const id = setInterval(() => {
      checkBackendHealth().then(setBackendStatus);
    }, 15000);
    return () => clearInterval(id);
  }, []);

  if (!launched) {
    return (
      <LandingPage
        backendOnline={backendStatus.online && backendStatus.model_loaded}
        onLaunch={() => setLaunched(true)}
      />
    );
  }

  return (
    <Dashboard
      backendStatus={backendStatus}
      onBackToLanding={() => setLaunched(false)}
    />
  );
}
