import { useEffect, useMemo, useRef, useState } from 'react';
import { InferenceSimulator } from '../engine/simulator';
import type { SimulatorSnapshot } from '../engine/simulator';
import type { HardwareConfig } from '../engine/types';
import type { SimulatorOptions } from '../engine/defaults';
import { useI18n } from '../i18n';
import { LineChart } from '../components/Charts';
import { KvBlockCanvas } from '../components/KvBlockGrid';
import {
  Badge,
  ProgressBar,
  SegmentedControl,
  SelectField,
  SliderField,
  ToggleRow,
} from '../components/Controls';

type PresetId = 'chat' | 'longdoc' | 'code' | 'burst' | 'kvp';

const PRESETS: Record<PresetId, Partial<SimulatorOptions>> = {
  chat: {
    tp: 2,
    arrivalRate: 2.5,
    avgInputTokens: 1024,
    avgOutputTokens: 256,
    sharedPrefixTokens: 512,
    templates: 2,
    trafficPattern: 'poisson',
    maxNumSeqs: 128,
    maxNumBatchedTokens: 2048,
    enableChunkedPrefill: true,
    enablePrefixCaching: true,
    enablePreemption: true,
  },
  longdoc: {
    tp: 2,
    arrivalRate: 3,
    avgInputTokens: 4096,
    avgOutputTokens: 384,
    sharedPrefixTokens: 3072,
    templates: 1,
    trafficPattern: 'poisson',
    maxNumSeqs: 96,
    maxNumBatchedTokens: 2048,
    enableChunkedPrefill: true,
    enablePrefixCaching: true,
    enablePreemption: true,
  },
  code: {
    tp: 2,
    arrivalRate: 12,
    avgInputTokens: 512,
    avgOutputTokens: 64,
    sharedPrefixTokens: 128,
    templates: 4,
    trafficPattern: 'poisson',
    maxNumSeqs: 192,
    maxNumBatchedTokens: 1024,
    enableChunkedPrefill: true,
    enablePrefixCaching: true,
    enablePreemption: true,
  },
  burst: {
    tp: 2,
    arrivalRate: 6,
    avgInputTokens: 1536,
    avgOutputTokens: 256,
    sharedPrefixTokens: 512,
    templates: 2,
    trafficPattern: 'burst',
    maxNumSeqs: 128,
    maxNumBatchedTokens: 2048,
    enableChunkedPrefill: true,
    enablePrefixCaching: true,
    enablePreemption: true,
  },
  kvp: {
    tp: 1,
    arrivalRate: 6,
    avgInputTokens: 2048,
    avgOutputTokens: 1024,
    sharedPrefixTokens: 0,
    templates: 6,
    trafficPattern: 'poisson',
    maxNumSeqs: 256,
    maxNumBatchedTokens: 4096,
    enableChunkedPrefill: true,
    enablePrefixCaching: true,
    enablePreemption: true,
  },
};

export function SimulatorView({
  hardware,
  options,
  onOptionsChange,
  active,
  runRequestId = 0,
  isCalibrated = false,
}: {
  hardware: HardwareConfig;
  options: SimulatorOptions;
  onOptionsChange: (next: SimulatorOptions) => void;
  active: boolean;
  runRequestId?: number;
  isCalibrated?: boolean;
}) {
  const { t } = useI18n();
  const simRef = useRef<InferenceSimulator | null>(null);
  if (!simRef.current) {
    const sim = new InferenceSimulator({ ...options, hardware });
    sim.advanceBy(16000);
    simRef.current = sim;
  }

  const [snapshot, setSnapshot] = useState<SimulatorSnapshot>(() =>
    simRef.current!.getSnapshot(),
  );
  const [running, setRunning] = useState(
    () =>
      !(
        typeof window !== 'undefined' &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches
      ),
  );
  const [speed, setSpeed] = useState<number>(1);
  const [activePreset, setActivePreset] = useState<PresetId | null>('chat');

  useEffect(() => {
    const sim = simRef.current!;
    sim.updateConfig({ ...options, hardware });
    if (sim.simTimeMs === 0) sim.advanceBy(8000);
    setSnapshot(sim.getSnapshot());
  }, [hardware, options]);

  useEffect(() => {
    if (runRequestId > 0) setRunning(true);
  }, [runRequestId]);

  useEffect(() => {
    if (!active || !running) return;
    let rafId = 0;
    let lastWall = performance.now();
    let lastPaint = 0;
    const tick = (now: number) => {
      const dtWall = Math.max(0, Math.min(100, now - lastWall));
      lastWall = now;
      const sim = simRef.current!;
      sim.advanceBy(Math.min(500, dtWall * speed));
      if (now - lastPaint >= 50) {
        lastPaint = now;
        setSnapshot(sim.getSnapshot());
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [active, running, speed]);

  const updateOptions = (patch: Partial<SimulatorOptions>, fromPreset = false) => {
    if (!fromPreset) setActivePreset(null);
    onOptionsChange({ ...options, ...patch });
  };

  const applyPreset = (id: PresetId) => {
    setActivePreset(id);
    onOptionsChange({ ...options, ...PRESETS[id] });
    setRunning(true);
  };

  const handleStep = () => {
    simRef.current!.advanceBy(1000);
    setSnapshot(simRef.current!.getSnapshot());
  };

  const handleReset = () => {
    simRef.current!.reset();
    simRef.current!.advanceBy(8000);
    setSnapshot(simRef.current!.getSnapshot());
  };

  const hist = snapshot.history;
  const xs = useMemo(() => hist.map((h) => Number((h.t / 1000).toFixed(2))), [hist]);
  const tpsSeries = useMemo(() => [hist.map((h) => h.tps)], [hist]);
  const ttftSeries = useMemo(() => [hist.map((h) => h.ttftMs)], [hist]);
  const tpotSeries = useMemo(() => [hist.map((h) => h.tpotMs)], [hist]);

  const rows = snapshot.activeRequests.slice(0, 16);
  const totalInFlight = snapshot.runningCount + snapshot.waitingCount;
  const chartAccent = 'var(--color-series-measured)';

  const tpChoices = Array.from(
    new Set([1, 2, 4, 8, ...(options.tp > 8 ? [options.tp] : [])]),
  ).sort((a, b) => a - b);

  return (
    <div className="view-stack">
      <div className="view-head">
        <div className="view-head-copy">
          <h1>{t('sim.title')}</h1>
          <p className="lede">{t('sim.lede')}</p>
        </div>
      </div>

      <div className="preset-bar" aria-label={t('sim.presetLabel')}>
        <div className="seg seg-wrap" role="group" aria-label={t('sim.presetLabel')}>
          {(['chat', 'longdoc', 'code', 'burst', 'kvp'] as PresetId[]).map((id) => (
            <button
              key={id}
              type="button"
              className={`seg-item${activePreset === id ? ' is-active' : ''}`}
              aria-pressed={activePreset === id}
              onClick={() => applyPreset(id)}
            >
              {t(`preset.${id}.name`)}
            </button>
          ))}
        </div>
        <SegmentedControl
          ariaLabel={t('sim.pattern')}
          value={options.trafficPattern}
          options={[
            { value: 'poisson', label: t('sim.pattern.poisson') },
            { value: 'burst', label: t('sim.pattern.burst') },
          ]}
          onChange={(v) =>
            updateOptions({ trafficPattern: v as SimulatorOptions['trafficPattern'] })
          }
        />
      </div>
      <p className="preset-desc">
        {activePreset ? t(`preset.${activePreset}.desc`) : t('sim.tryHint')}
      </p>

      <div className="workbench-grid">
        <section className="panel lens-panel" aria-labelledby="sim-lens-h">
          <div className="lens-head">
            <div className="lens-title-block">
              <h2 id="sim-lens-h">{t('sim.lensTitle')}</h2>
              <div className="hero-figure-row">
                <span className="hero-figure num">
                  {Math.round(snapshot.throughputTokensPerSec).toLocaleString()}
                </span>
                <span className="hero-unit">{t('sim.tokensPerSecUnit')}</span>
              </div>
              <p className="hero-caption">{t('sim.throughput')}</p>
            </div>
            <div className="lens-transport">
              <div className="btn-row">
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => setRunning((r) => !r)}
                >
                  {running ? t('sim.pause') : t('sim.play')}
                </button>
                <button type="button" className="btn" onClick={handleStep}>
                  {t('sim.step')}
                </button>
                <button type="button" className="btn" onClick={handleReset}>
                  {t('sim.reset')}
                </button>
              </div>
              <SegmentedControl
                label={t('sim.speed')}
                ariaLabel={t('sim.speed')}
                value={speed}
                options={[
                  { value: 0.5, label: '0.5x' },
                  { value: 1, label: '1x' },
                  { value: 2, label: '2x' },
                  { value: 5, label: '5x' },
                ]}
                onChange={setSpeed}
              />
            </div>
          </div>

          <div className="stat-strip">
            <div className="stat-item">
              <span className="stat-label">{t('sim.stat.running')}</span>
              <span className="stat-value num">{snapshot.runningCount}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">{t('sim.stat.waiting')}</span>
              <span className="stat-value num">{snapshot.waitingCount}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">{t('sim.stat.kvUsed')}</span>
              <span className="stat-value num">
                {(snapshot.usedKvRatio * 100).toFixed(1)}%
              </span>
            </div>
            <div className="stat-item">
              <span className="stat-label">{t('sim.stat.preemptions')}</span>
              <span className="stat-value num">{snapshot.preemptions}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">{t('sim.stat.hitRate')}</span>
              <span className="stat-value num">
                {(snapshot.windowPrefixHitRate * 100).toFixed(0)}%
              </span>
            </div>
          </div>

          <KvBlockCanvas
            blockStates={snapshot.blockStates}
            totalBlocks={snapshot.totalBlocks}
          />

          <div className="lens-meta-row">
            <span className="meta-chip">{hardware.model.label}</span>
            <span className="meta-chip">{hardware.gpu.label}</span>
            <span className="meta-chip">{hardware.quant.label}</span>
            <span className="meta-chip num">TP={options.tp}</span>
            {isCalibrated ? <Badge tone="ok">{t('sim.calibratedChip')}</Badge> : null}
            <span className="meta-chip num">
              {t('sim.simClock')} {(snapshot.simTimeMs / 1000).toFixed(1)}s
            </span>
          </div>
        </section>

        <div className="side-stack">
          <section className="panel traces-panel" aria-labelledby="sim-traces-h">
            <div className="section-head">
              <h2 id="sim-traces-h">{t('sim.tracesTitle')}</h2>
              <span className="section-meta num">
                TTFT p95 {snapshot.ttftP95Ms.toFixed(0)} ms
              </span>
            </div>
            <div className="trace-stack">
              <LineChart
                title={t('sim.chart.tps')}
                series={[{ label: t('sim.throughput'), colorVar: chartAccent, values: tpsSeries[0] }]}
                xValues={xs}
                height={126}
                ariaLabel={t('sim.chart.tps')}
                emptyText={t('sim.warmup')}
              />
              <LineChart
                title={t('sim.chart.ttft')}
                series={[{ label: 'TTFT p50', colorVar: chartAccent, values: ttftSeries[0] }]}
                xValues={xs}
                height={126}
                ariaLabel={t('sim.chart.ttft')}
                emptyText={t('sim.warmup')}
              />
              <LineChart
                title={t('sim.chart.tpot')}
                series={[{ label: 'TPOT', colorVar: chartAccent, values: tpotSeries[0] }]}
                xValues={xs}
                height={126}
                ariaLabel={t('sim.chart.tpot')}
                emptyText={t('sim.warmup')}
              />
            </div>
          </section>

          <section className="panel policies-panel" aria-labelledby="sim-policies-h">
            <h2 id="sim-policies-h">{t('sim.schedulerTitle')}</h2>
            <div className="toggle-list">
              <ToggleRow
                label={t('sim.toggle.chunked')}
                hint={t('sim.toggle.chunked.hint')}
                checked={options.enableChunkedPrefill}
                onChange={(v) => updateOptions({ enableChunkedPrefill: v })}
              />
              <ToggleRow
                label={t('sim.toggle.prefix')}
                hint={t('sim.toggle.prefix.hint')}
                checked={options.enablePrefixCaching}
                onChange={(v) => updateOptions({ enablePrefixCaching: v })}
              />
              <ToggleRow
                label={t('sim.toggle.preempt')}
                hint={t('sim.toggle.preempt.hint')}
                checked={options.enablePreemption}
                onChange={(v) => updateOptions({ enablePreemption: v })}
              />
            </div>
          </section>
        </div>
      </div>

      <section className="panel" aria-labelledby="sim-params-h">
        <div className="section-head">
          <h2 id="sim-params-h">{t('sim.controlsTitle')}</h2>
          <span className="section-meta">
            {t('sim.totalBlocks')} <span className="num">{snapshot.totalBlocks.toLocaleString()}</span>
          </span>
        </div>
        <div className="form-grid">
          <SliderField
            label={t('sim.arrivalRate')}
            value={options.arrivalRate}
            min={0.2}
            max={24}
            step={0.2}
            unit={t('unit.qps')}
            onChange={(v) => updateOptions({ arrivalRate: v })}
          />
          <SliderField
            label={t('sim.maxBatchedTokens')}
            value={options.maxNumBatchedTokens}
            min={256}
            max={8192}
            step={256}
            unit={t('common.tokens')}
            onChange={(v) => updateOptions({ maxNumBatchedTokens: v })}
          />
          <SliderField
            label={t('sim.avgInput')}
            value={options.avgInputTokens}
            min={128}
            max={8192}
            step={128}
            unit={t('common.tokens')}
            onChange={(v) => updateOptions({ avgInputTokens: v })}
          />
          <SliderField
            label={t('sim.maxNumSeqs')}
            value={options.maxNumSeqs}
            min={8}
            max={512}
            step={8}
            onChange={(v) => updateOptions({ maxNumSeqs: v })}
          />
          <SliderField
            label={t('sim.avgOutput')}
            value={options.avgOutputTokens}
            min={32}
            max={2048}
            step={32}
            unit={t('common.tokens')}
            onChange={(v) => updateOptions({ avgOutputTokens: v })}
          />
          <SliderField
            label={t('sim.sharedPrefix')}
            value={options.sharedPrefixTokens}
            min={0}
            max={8192}
            step={64}
            unit={t('common.tokens')}
            onChange={(v) => updateOptions({ sharedPrefixTokens: v })}
          />
          <SliderField
            label={t('sim.templates')}
            value={options.templates}
            min={1}
            max={8}
            step={1}
            onChange={(v) => updateOptions({ templates: v })}
          />
          <SelectField
            label={t('sim.tp')}
            value={options.tp}
            options={tpChoices.map((tp) => ({ value: tp, label: `TP=${tp}` }))}
            onChange={(v) => updateOptions({ tp: Number(v) })}
          />
        </div>
        <p className="try-hint">{t('sim.tryHint')}</p>
      </section>

      <section className="panel" aria-labelledby="sim-table-h">
        <div className="section-head">
          <h2 id="sim-table-h">{t('sim.tableTitle')}</h2>
          <span className="section-meta num">
            {t('sim.tableCount', { shown: rows.length, total: totalInFlight })}
          </span>
        </div>
        {rows.length === 0 ? (
          <div className="empty-state" role="status">
            <p className="empty-title">{t('sim.empty.title')}</p>
            <p className="empty-body">{t('sim.empty.body')}</p>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">{t('sim.col.id')}</th>
                  <th scope="col">{t('sim.col.state')}</th>
                  <th scope="col">{t('sim.col.progress')}</th>
                  <th scope="col" className="num">{t('sim.col.prompt')}</th>
                  <th scope="col" className="num">{t('sim.col.output')}</th>
                  <th scope="col" className="num">{t('sim.col.blocks')}</th>
                  <th scope="col" className="num">{t('sim.col.ttft')}</th>
                  <th scope="col" className="num">{t('sim.col.elapsed')}</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => {
                  const ratio =
                    r.state === 'waiting'
                      ? 0
                      : r.state === 'prefill'
                        ? (0.3 * r.computedPromptTokens) / Math.max(1, r.promptTokens)
                        : 0.3 + (0.7 * r.generatedTokens) / Math.max(1, r.maxOutputTokens);
                  const pctText =
                    r.state === 'waiting'
                      ? t('sim.state.waiting')
                      : r.state === 'prefill'
                        ? `${Math.min(99, Math.round((r.computedPromptTokens / Math.max(1, r.promptTokens)) * 100))}%`
                        : `${Math.min(100, Math.round((r.generatedTokens / Math.max(1, r.maxOutputTokens)) * 100))}%`;
                  return (
                    <tr key={r.id}>
                      <td data-label={t('sim.col.id')} className="num cell-strong">
                        #{r.id}
                      </td>
                      <td data-label={t('sim.col.state')}>
                        <Badge
                          tone={
                            r.state === 'decode'
                              ? 'accent'
                              : r.state === 'prefill'
                                ? 'warn'
                                : 'neutral'
                          }
                        >
                          {t(`sim.state.${r.state}`)}
                        </Badge>
                      </td>
                      <td data-label={t('sim.col.progress')}>
                        <span className="progress-cell-inner">
                          <ProgressBar
                            ratio={ratio}
                            tone={r.state === 'prefill' ? 'cache' : 'accent'}
                          />
                          <span className="num progress-label">{pctText}</span>
                        </span>
                      </td>
                      <td data-label={t('sim.col.prompt')} className="num">
                        {r.promptTokens.toLocaleString()}
                      </td>
                      <td data-label={t('sim.col.output')} className="num">
                        {r.generatedTokens} / {r.maxOutputTokens}
                      </td>
                      <td data-label={t('sim.col.blocks')} className="num">
                        {r.blocksCount}
                      </td>
                      <td data-label={t('sim.col.ttft')} className="num">
                        {r.ttftMs !== null ? `${Math.round(r.ttftMs)} ms` : '-'}
                      </td>
                      <td data-label={t('sim.col.elapsed')} className="num">
                        {(r.waitMs / 1000).toFixed(2)}s
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
