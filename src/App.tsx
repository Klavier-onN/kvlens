import { useEffect, useState } from 'react';
import { useI18n } from './i18n';
import {
  DEFAULT_BW_EFFICIENCY,
  DEFAULT_HARDWARE,
  DEFAULT_MFU,
  DEFAULT_PLANNER_OPTIONS,
  DEFAULT_SIM_OPTIONS,
  DEFAULT_WORKLOAD,
} from './engine/defaults';
import type { SimulatorOptions } from './engine/defaults';
import type { HardwareConfig, PlannerOptions, WorkloadConfig } from './engine/types';
import { SimulatorView } from './views/SimulatorView';
import { PlannerView } from './views/PlannerView';
import { BenchmarkView } from './views/BenchmarkView';

type TabId = 'simulator' | 'planner' | 'benchmark';

const VALID_TABS: TabId[] = ['simulator', 'planner', 'benchmark'];

function readTabFromUrl(): TabId {
  if (typeof window === 'undefined') return 'simulator';
  const raw = new URLSearchParams(window.location.search).get('tab');
  return VALID_TABS.includes(raw as TabId) ? (raw as TabId) : 'simulator';
}

export function App() {
  const { lang, setLang, t } = useI18n();
  const [tab, setTabState] = useState<TabId>(readTabFromUrl);

  const [hw, setHw] = useState<HardwareConfig>(DEFAULT_HARDWARE);
  const [workload, setWorkload] = useState<WorkloadConfig>(DEFAULT_WORKLOAD);
  const [plannerOptions, setPlannerOptions] = useState<PlannerOptions>(DEFAULT_PLANNER_OPTIONS);
  const [simOptions, setSimOptions] = useState<SimulatorOptions>(DEFAULT_SIM_OPTIONS);
  const [simRunRequestId, setSimRunRequestId] = useState(0);
  const [calibrated, setCalibrated] = useState(false);

  useEffect(() => {
    const onPop = () => setTabState(readTabFromUrl());
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const setTab = (next: TabId) => {
    setTabState(next);
    try {
      const url = new URL(window.location.href);
      if (next === 'simulator') url.searchParams.delete('tab');
      else url.searchParams.set('tab', next);
      window.history.replaceState({}, '', url.toString());
    } catch {
      // Ignore URL update failures in restricted environments.
    }
  };

  const handleResetCalibration = () => {
    setHw((prev) => ({
      ...prev,
      bwEfficiency: DEFAULT_BW_EFFICIENCY,
      mfu: DEFAULT_MFU,
    }));
    setCalibrated(false);
  };

  const handleVerifyInSimulator = (payload: {
    tp: number;
    avgInputTokens: number;
    avgOutputTokens: number;
    sharedPrefixTokens: number;
    maxNumSeqs: number;
    enablePrefixCaching: boolean;
    enableChunkedPrefill: boolean;
  }) => {
    setSimOptions((prev) => ({
      ...prev,
      tp: payload.tp,
      avgInputTokens: payload.avgInputTokens,
      avgOutputTokens: payload.avgOutputTokens,
      sharedPrefixTokens: payload.sharedPrefixTokens,
      maxNumSeqs: payload.maxNumSeqs,
      enablePrefixCaching: payload.enablePrefixCaching,
      enableChunkedPrefill: payload.enableChunkedPrefill,
    }));
    setSimRunRequestId((n) => n + 1);
    setTab('simulator');
    window.scrollTo({ top: 0, behavior: 'auto' });
  };

  return (
    <div className="app-shell">
      <header className="topbar-wrap">
        <div className="topbar container">
          <div className="topbar-inner">
            <a
              href="./"
              className="brand-link"
              aria-label="KVLens"
              onClick={(e) => {
                e.preventDefault();
                setTab('simulator');
              }}
            >
              <svg
                className="brand-mark"
                width="26"
                height="26"
                viewBox="0 0 28 28"
                fill="none"
                aria-hidden="true"
              >
                <rect
                  x="1.5"
                  y="1.5"
                  width="25"
                  height="25"
                  rx="7"
                  stroke="currentColor"
                  strokeWidth="1.8"
                />
                <circle cx="14" cy="14" r="7" stroke="currentColor" strokeWidth="1.8" />
                <circle cx="14" cy="14" r="2.5" fill="currentColor" />
              </svg>
              <span className="brand-name">KVLens</span>
              <span className="brand-sub">{t('app.tagline')}</span>
            </a>

            <nav className="main-nav" aria-label={t('nav.aria')}>
              {VALID_TABS.map((id) => (
                <button
                  key={id}
                  type="button"
                  className={`nav-tab${tab === id ? ' is-active' : ''}`}
                  aria-current={tab === id ? 'page' : undefined}
                  onClick={() => setTab(id)}
                >
                  {t(`nav.${id}`)}
                </button>
              ))}
            </nav>

            <div className="lang-switch seg" role="group" aria-label={t('lang.aria')}>
              <button
                type="button"
                className={`seg-item seg-item-sm${lang === 'zh' ? ' is-active' : ''}`}
                aria-pressed={lang === 'zh'}
                onClick={() => setLang('zh')}
              >
                中文
              </button>
              <button
                type="button"
                className={`seg-item seg-item-sm${lang === 'en' ? ' is-active' : ''}`}
                aria-pressed={lang === 'en'}
                onClick={() => setLang('en')}
              >
                EN
              </button>
            </div>
          </div>
        </div>
      </header>

      <main className="main-container container">
        <div className="view-container" hidden={tab !== 'simulator'}>
          <SimulatorView
            hardware={hw}
            options={simOptions}
            onOptionsChange={setSimOptions}
            active={tab === 'simulator'}
            runRequestId={simRunRequestId}
          />
        </div>
        <div className="view-container" hidden={tab !== 'planner'}>
          <PlannerView
            hw={hw}
            onHwChange={setHw}
            workload={workload}
            onWorkloadChange={setWorkload}
            plannerOptions={plannerOptions}
            onPlannerOptionsChange={setPlannerOptions}
            calibrated={calibrated}
            onResetCalibration={handleResetCalibration}
            onVerifyInSimulator={handleVerifyInSimulator}
          />
        </div>
        <div className="view-container" hidden={tab !== 'benchmark'}>
          <BenchmarkView
            hw={hw}
            onHwChange={setHw}
            onResetCalibration={handleResetCalibration}
            onCalibrationApplied={() => setCalibrated(true)}
            onGoPlanner={() => {
              setTab('planner');
              window.scrollTo({ top: 0, behavior: 'auto' });
            }}
          />
        </div>
      </main>

      <footer className="site-footer container">
        <p className="footer-note">{t('footer.methodology')}</p>
      </footer>
    </div>
  );
}
