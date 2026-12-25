import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { SimulatorOptions } from './engine/defaults';
import type {
  CalibrationProfile,
  CalibrationProfilesMap,
  HardwareConfig,
  PlannerOptions,
  WorkloadConfig,
} from './engine/types';
import { applyCalibrationProfile } from './engine/calibrationProfile';
import {
  buildShareUrl,
  createDefaultShareableState,
  parseShareableState,
} from './engine/urlState';
import type { AppTabId, ShareableAppState } from './engine/urlState';
import type { GpuSpec, ModelSpec } from './data/hardware';
import { SimulatorView } from './views/SimulatorView';
import { PlannerView } from './views/PlannerView';
import { BenchmarkView } from './views/BenchmarkView';
import { CopyButton } from './components/Controls';
import { useI18n } from './i18n';

type Tab = AppTabId;

const VALID_TABS: Tab[] = ['simulator', 'planner', 'benchmark'];
const CALIBRATION_STORAGE_KEY = 'kvlens.calibrationProfiles';

function loadStoredProfiles(): CalibrationProfilesMap {
  try {
    const raw = localStorage.getItem(CALIBRATION_STORAGE_KEY);
    if (!raw) return {};
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return {};
    const out: CalibrationProfilesMap = {};
    for (const [key, value] of Object.entries(parsed as Record<string, unknown>)) {
      if (!value || typeof value !== 'object') continue;
      const p = value as Partial<CalibrationProfile>;
      if (
        p.fingerprint === key &&
        typeof p.bwEfficiency === 'number' &&
        typeof p.mfu === 'number' &&
        Number.isFinite(p.bwEfficiency) &&
        Number.isFinite(p.mfu)
      ) {
        out[key] = p as CalibrationProfile;
      }
    }
    return out;
  } catch {
    return {};
  }
}

export function App() {
  const { lang, setLang, t } = useI18n();

  const [initialState] = useState<ShareableAppState>(() => {
    const defaults = createDefaultShareableState();
    if (typeof window === 'undefined') return defaults;
    return parseShareableState(window.location.search, defaults);
  });

  const [tab, setTabState] = useState<Tab>(initialState.tab);
  const [hw, setHw] = useState<HardwareConfig>(initialState.hw);
  const [workload, setWorkload] = useState<WorkloadConfig>(initialState.workload);
  const [plannerOptions, setPlannerOptions] = useState<PlannerOptions>(
    initialState.plannerOptions,
  );
  const [simOptions, setSimOptions] = useState<SimulatorOptions>(initialState.simOptions);
  const [customModels, setCustomModels] = useState<ModelSpec[]>(initialState.customModels);
  const [customGpus, setCustomGpus] = useState<GpuSpec[]>(initialState.customGpus);
  const [simRunRequestId, setSimRunRequestId] = useState(0);
  const [focusTpRequest, setFocusTpRequest] = useState<{ tp: number; id: number } | null>(null);
  const [calibrationProfiles, setCalibrationProfiles] =
    useState<CalibrationProfilesMap>(loadStoredProfiles);

  useEffect(() => {
    try {
      localStorage.setItem(CALIBRATION_STORAGE_KEY, JSON.stringify(calibrationProfiles));
    } catch {
      // Ignore storage quota or privacy-mode write errors.
    }
  }, [calibrationProfiles]);

  const shareState: ShareableAppState = useMemo(
    () => ({ tab, hw, workload, plannerOptions, simOptions, customModels, customGpus }),
    [tab, hw, workload, plannerOptions, simOptions, customModels, customGpus],
  );
  const shareStateRef = useRef(shareState);
  shareStateRef.current = shareState;

  const shareUrl = useMemo(
    () =>
      typeof window !== 'undefined'
        ? buildShareUrl(shareState, window.location.href)
        : '',
    [shareState],
  );

  useEffect(() => {
    const timer = window.setTimeout(() => {
      const nextUrl = buildShareUrl(shareState, window.location.href);
      if (nextUrl !== window.location.href) {
        window.history.replaceState({}, '', nextUrl);
      }
    }, 180);
    return () => window.clearTimeout(timer);
  }, [shareState]);

  useEffect(() => {
    const onPopState = () => {
      const next = parseShareableState(
        window.location.search,
        shareStateRef.current,
      );
      setTabState(next.tab);
      setHw(next.hw);
      setWorkload(next.workload);
      setPlannerOptions(next.plannerOptions);
      setSimOptions(next.simOptions);
      setCustomModels(next.customModels);
      setCustomGpus(next.customGpus);
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const setTab = useCallback((next: Tab) => {
    setTabState(next);
    window.history.replaceState(
      {},
      '',
      buildShareUrl({ ...shareStateRef.current, tab: next }, window.location.href),
    );
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, []);

  const handleSimOptionsChange = useCallback((next: SimulatorOptions) => {
    setSimOptions(next);
  }, []);

  const handleVerifyInSimulator = useCallback(
    (payload: {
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
    },
    [setTab],
  );

  const handleSaveCalibrationProfile = useCallback((profile: CalibrationProfile) => {
    setCalibrationProfiles((prev) => ({ ...prev, [profile.fingerprint]: profile }));
  }, []);

  const handleResetCalibration = useCallback((fingerprint?: string) => {
    setCalibrationProfiles((prev) => {
      if (!fingerprint) return {};
      const next = { ...prev };
      delete next[fingerprint];
      return next;
    });
  }, []);

  const handleAddCustomModel = useCallback((model: ModelSpec) => {
    setCustomModels((prev) => [...prev.filter((m) => m.id !== model.id), model]);
    setHw((prev) => ({
      ...prev,
      model,
      maxModelLen: Math.min(prev.maxModelLen, model.maxContext),
    }));
  }, []);

  const handleAddCustomGpu = useCallback((gpu: GpuSpec) => {
    setCustomGpus((prev) => [...prev.filter((g) => g.id !== gpu.id), gpu]);
    setHw((prev) => ({ ...prev, gpu }));
  }, []);

  const handleGoPlanner = useCallback(
    (tp: number) => {
      setFocusTpRequest((prev) => ({ tp, id: (prev?.id ?? 0) + 1 }));
      setTab('planner');
      window.scrollTo({ top: 0, behavior: 'auto' });
    },
    [setTab],
  );

  const simCalibration = useMemo(
    () => applyCalibrationProfile(hw, simOptions.tp, calibrationProfiles),
    [hw, simOptions.tp, calibrationProfiles],
  );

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

            <div className="topbar-actions">
              <CopyButton text={shareUrl} label={t('common.shareLink')} />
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
        </div>
      </header>

      <main className="main-container container">
        <div className="view-container" hidden={tab !== 'simulator'}>
          <SimulatorView
            hardware={simCalibration.hardware}
            options={simOptions}
            onOptionsChange={handleSimOptionsChange}
            active={tab === 'simulator'}
            runRequestId={simRunRequestId}
            isCalibrated={Boolean(simCalibration.profile)}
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
            calibrationProfiles={calibrationProfiles}
            onResetCalibration={handleResetCalibration}
            customModels={customModels}
            onAddCustomModel={handleAddCustomModel}
            customGpus={customGpus}
            onAddCustomGpu={handleAddCustomGpu}
            focusTpRequest={focusTpRequest}
            onVerifyInSimulator={handleVerifyInSimulator}
          />
        </div>
        <div className="view-container" hidden={tab !== 'benchmark'}>
          <BenchmarkView
            hw={hw}
            onHwChange={setHw}
            onResetCalibration={handleResetCalibration}
            onSaveCalibrationProfile={handleSaveCalibrationProfile}
            calibrationProfiles={calibrationProfiles}
            onGoPlanner={handleGoPlanner}
          />
        </div>
      </main>

      <footer className="site-footer container">
        <p className="footer-note">{t('footer.methodology')}</p>
      </footer>
    </div>
  );
}
