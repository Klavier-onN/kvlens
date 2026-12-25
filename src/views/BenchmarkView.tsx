import { useMemo, useState } from 'react';
import { findGpu, findModel, findQuant } from '../data/hardware';
import { EXAMPLE_REPORTS } from '../data/exampleReports';
import type { ExampleReportEntry } from '../data/exampleReports';
import {
  calibrateHardwareFromBenchmark,
  comparePredictionToBenchmark,
  createSyntheticBenchmark,
  getLevelMode,
  parseBenchmarkReport,
} from '../engine/benchmark';
import {
  createCalibrationProfile,
  findCalibrationProfile,
} from '../engine/calibrationProfile';
import { DEFAULT_BW_EFFICIENCY, DEFAULT_MFU } from '../engine/defaults';
import type {
  BenchMode,
  BenchmarkReport,
  BenchLevelResult,
  CalibrationProfile,
  CalibrationProfilesMap,
  HardwareConfig,
} from '../engine/types';
import { useI18n } from '../i18n';
import { LineChart } from '../components/Charts';
import {
  Badge,
  CopyButton,
  SegmentedControl,
  SelectField,
  TextInputField,
} from '../components/Controls';

type LevelRow = BenchLevelResult;

function shq(value: string): string {
  if (!value) return "''";
  if (/^[A-Za-z0-9_@%+=:,./-]+$/.test(value)) return value;
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

function guessTpFromNote(note?: string, model?: string): number {
  const text = `${note ?? ''} ${model ?? ''}`;
  const tpMatch = /TP\s*=?\s*(\d+)/i.exec(text);
  if (tpMatch) {
    const n = Number(tpMatch[1]);
    if (n >= 1 && n <= 64) return n;
  }
  const multiMatch = /(\d+)\s*[x×]\s*(?:L40S|L40|H100|H200|A100|A800|H800|H20|B200|4090|5090|MI300X)/i.exec(text);
  if (multiMatch) {
    const n = Number(multiMatch[1]);
    if (n >= 1 && n <= 64) return n;
  }
  return 1;
}

function medianAbsPctBias(ratios: number[]): number {
  const valid = ratios.filter((r) => Number.isFinite(r)).sort((a, b) => a - b);
  if (valid.length === 0) return 0;
  const mid = Math.floor(valid.length / 2);
  return valid.length % 2 === 1 ? valid[mid] : (valid[mid - 1] + valid[mid]) / 2;
}

export function BenchmarkView({
  hw,
  onHwChange,
  onResetCalibration,
  onSaveCalibrationProfile,
  calibrationProfiles,
  onGoPlanner,
}: {
  hw: HardwareConfig;
  onHwChange: (next: HardwareConfig) => void;
  onResetCalibration: (fingerprint?: string) => void;
  onSaveCalibrationProfile: (profile: CalibrationProfile) => void;
  calibrationProfiles: CalibrationProfilesMap;
  onGoPlanner: (tp: number) => void;
}) {
  const { t } = useI18n();

  const [url, setUrl] = useState('http://127.0.0.1:8000/v1');
  const [modelName, setModelName] = useState(hw.model.hfRepo);
  const [loadMode, setLoadMode] = useState<BenchMode>('closed-loop');
  const [concurrency, setConcurrency] = useState('1,4,8,16,32,64');
  const [qpsLevels, setQpsLevels] = useState('2,5,10,20');
  const [requests, setRequests] = useState('64');
  const [inputTokens, setInputTokens] = useState('1024');
  const [outputTokens, setOutputTokens] = useState('256');
  const [prefixTokens, setPrefixTokens] = useState('0');
  const [hwNote, setHwNote] = useState('');
  const [cliMode, setCliMode] = useState<'local' | 'installed'>('local');

  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [benchTp, setBenchTp] = useState(2);
  const [calBaseline, setCalBaseline] = useState<HardwareConfig>(hw);
  const [calMode, setCalMode] = useState<'before' | 'after'>('after');
  const [ttftMetric, setTtftMetric] = useState<'first' | 'answer'>('first');
  const [appliedFp, setAppliedFp] = useState<string | null>(null);
  const [selectedExampleId, setSelectedExampleId] = useState('');
  const [parseError, setParseError] = useState<string | null>(null);
  const [isReading, setIsReading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  const cliCommand = useMemo(() => {
    const prog =
      cliMode === 'local'
        ? ['PYTHONPATH=bench/src python3 -m kvlens']
        : ['kvlens-bench'];
    const args: [string, string][] = [
      ['--url', url.trim() || 'http://127.0.0.1:8000/v1'],
      ['--model', modelName.trim() || hw.model.hfRepo || 'kvlens-model'],
    ];
    if (loadMode === 'open-loop') {
      args.push(['--qps', qpsLevels.trim() || '2,5,10,20']);
    } else {
      args.push(['--concurrency', concurrency.trim() || '1,4,8,16,32,64']);
    }
    args.push(
      ['--requests', String(Math.max(1, Number(requests) || 64))],
      ['--input-tokens', String(Math.max(16, Number(inputTokens) || 1024))],
      ['--output-tokens', String(Math.max(1, Number(outputTokens) || 256))],
    );
    const p = Number(prefixTokens);
    if (Number.isFinite(p) && p > 0) args.push(['--shared-prefix-tokens', String(Math.round(p))]);
    if (hwNote.trim()) args.push(['--hardware-note', hwNote.trim()]);
    args.push(['--out', 'kvlens-results.json']);
    const parts = [...prog, ...args.map(([k, v]) => `${k} ${shq(v)}`)];
    return parts.join(' \\\n  ');
  }, [cliMode, url, modelName, loadMode, qpsLevels, concurrency, requests, inputTokens, outputTokens, prefixTokens, hwNote, hw.model.hfRepo]);

  const acceptReport = (parsed: BenchmarkReport, targetOverride?: HardwareConfig) => {
    const baseHw = targetOverride ?? hw;
    setReport(parsed);
    setParseError(null);
    setBenchTp(guessTpFromNote(parsed.hardwareNote, parsed.model));
    setCalBaseline(baseHw);
    setAppliedFp(null);
    setCalMode('after');
    setTtftMetric('first');
    setNotice(null);
    if (parsed.model) setModelName(parsed.model);
    const inferredMode =
      parsed.config.mode ??
      getLevelMode(parsed.levels[0], parsed);
    setLoadMode(inferredMode);
  };

  const handleFile = async (file: File | undefined) => {
    if (!file) return;
    setIsReading(true);
    setParseError(null);
    setNotice(null);
    setSelectedExampleId('');
    try {
      const text = await file.text();
      const json: unknown = JSON.parse(text);
      const parsed = parseBenchmarkReport(json);
      acceptReport(parsed);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsReading(false);
    }
  };

  const loadSample = () => {
    const sample = createSyntheticBenchmark();
    const matchedHw: HardwareConfig = {
      ...hw,
      model: findModel('qwen2.5-32b'),
      gpu: findGpu('l40s'),
      quant: findQuant('fp8'),
      kvBytes: 1,
      maxModelLen: 16384,
      bwEfficiency: DEFAULT_BW_EFFICIENCY,
      mfu: DEFAULT_MFU,
    };
    onHwChange(matchedHw);
    acceptReport(sample, matchedHw);
    setBenchTp(2);
    setSelectedExampleId('');
    setNotice(t('bench.sampleApplied'));
  };

  const loadExample = (entry: ExampleReportEntry) => {
    const model = findModel(entry.modelId);
    const matchedHw: HardwareConfig = {
      ...hw,
      model,
      gpu: findGpu(entry.gpuId),
      quant: findQuant(entry.quantId),
      kvBytes: entry.kvBytes,
      maxModelLen: Math.min(
        Math.max(16384, entry.report.config.inputTokens + entry.report.config.outputTokens),
        model.maxContext,
      ),
      bwEfficiency: DEFAULT_BW_EFFICIENCY,
      mfu: DEFAULT_MFU,
    };
    onHwChange(matchedHw);
    acceptReport(entry.report, matchedHw);
    setBenchTp(entry.tp);
    setSelectedExampleId(entry.id);
    setNotice(t('bench.exampleApplied'));
  };

  const calResult = useMemo(
    () => (report ? calibrateHardwareFromBenchmark(report, calBaseline, benchTp) : null),
    [report, calBaseline, benchTp],
  );

  const beforePoints = useMemo(
    () => (report ? comparePredictionToBenchmark(report, calBaseline, benchTp) : []),
    [report, calBaseline, benchTp],
  );

  const afterPoints = useMemo(
    () =>
      report && calResult
        ? comparePredictionToBenchmark(report, calResult.hardware, benchTp)
        : [],
    [report, calResult, benchTp],
  );

  const activePoints = calMode === 'after' ? afterPoints : beforePoints;
  const reportMode: BenchMode =
    activePoints[0]?.mode ?? report?.config.mode ?? (report ? getLevelMode(report.levels[0], report) : 'closed-loop');
  const isOpenLoop = reportMode === 'open-loop';
  const hasReasoningSplit = Boolean(
    report && report.levels.some((l) => l.ttftFirstMs !== undefined),
  );

  const loadX = activePoints.map((p) => p.load);
  const measuredTpot = activePoints.map((p) => p.measuredTpotMs);
  const ttftMeasuredValues = activePoints.map((p) =>
    hasReasoningSplit && ttftMetric === 'answer' ? p.measuredTtftP50Ms : p.measuredTtftFirstP50Ms,
  );
  const ttftPredictedValues = activePoints.map((p) =>
    hasReasoningSplit && ttftMetric === 'answer' ? p.predictedTtftP50Ms : p.predictedTtftFirstP50Ms,
  );

  const tpotBias =
    activePoints.length > 0
      ? medianAbsPctBias(
          activePoints.map((p) =>
            p.measuredTpotMs > 0 ? (p.predictedTpotMs / p.measuredTpotMs - 1) * 100 : 0,
          ),
        )
      : 0;
  const ttftBias =
    activePoints.length > 0
      ? medianAbsPctBias(
          ttftMeasuredValues.map((m, i) =>
            m > 0 ? (ttftPredictedValues[i] / m - 1) * 100 : 0,
          ),
        )
      : 0;

  const levelRows: LevelRow[] = report ? report.levels : [];
  const hasTopErrors = levelRows.some((l) => (l.topErrors?.length ?? 0) > 0);
  const signFmt = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(1)}%`;
  const existingProfile = report
    ? findCalibrationProfile(calibrationProfiles, calBaseline, benchTp)
    : undefined;

  const ttftChartTitle = !hasReasoningSplit
    ? t('bench.chart.ttft')
    : ttftMetric === 'answer'
      ? t('bench.chart.ttftAnswer')
      : t('bench.chart.ttftFirst');

  const loadColumnLabel = isOpenLoop ? t('bench.col.loadQps') : t('bench.col.conc');

  return (
    <div className="view-stack">
      <div className="view-head">
        <div className="view-head-copy">
          <h1>{t('bench.title')}</h1>
          <p className="lede">{t('bench.lede')}</p>
        </div>
      </div>

      <div className="bench-top-grid">
        <section className="panel" aria-labelledby="bench-cli-h">
          <div className="section-head">
            <h2 id="bench-cli-h">{t('bench.cliTitle')}</h2>
            <SegmentedControl
              ariaLabel={t('bench.cliTitle')}
              value={cliMode}
              options={[
                { value: 'local', label: t('bench.mode.local') },
                { value: 'installed', label: t('bench.mode.installed') },
              ]}
              onChange={(v) => setCliMode(v as 'local' | 'installed')}
            />
          </div>
          <p className="muted-note table-note">{t('bench.cliLede')}</p>
          <div className="top-space">
            <SegmentedControl
              label={t('bench.loadModeLabel')}
              value={loadMode}
              options={[
                { value: 'closed-loop', label: t('bench.loadMode.closed') },
                { value: 'open-loop', label: t('bench.loadMode.open') },
              ]}
              onChange={(v) => setLoadMode(v as BenchMode)}
            />
          </div>
          <div className="form-grid top-space">
            <TextInputField
              label={t('bench.url')}
              type="url"
              value={url}
              inputMode="url"
              onChange={setUrl}
            />
            <TextInputField
              label={t('bench.modelName')}
              value={modelName}
              onChange={setModelName}
            />
            {loadMode === 'open-loop' ? (
              <TextInputField
                label={t('bench.qpsLevels')}
                value={qpsLevels}
                hint={t('bench.qpsHint')}
                onChange={setQpsLevels}
              />
            ) : (
              <TextInputField
                label={t('bench.concurrency')}
                value={concurrency}
                hint={t('bench.axisClosedNote')}
                onChange={setConcurrency}
              />
            )}
            <TextInputField
              label={t('bench.requests')}
              type="number"
              min={1}
              value={requests}
              onChange={setRequests}
            />
            <TextInputField
              label={t('bench.inputTokens')}
              type="number"
              min={16}
              value={inputTokens}
              onChange={setInputTokens}
            />
            <TextInputField
              label={t('bench.outputTokens')}
              type="number"
              min={1}
              value={outputTokens}
              onChange={setOutputTokens}
            />
            <TextInputField
              label={t('bench.prefixTokens')}
              type="number"
              min={0}
              value={prefixTokens}
              onChange={setPrefixTokens}
            />
            <TextInputField
              label={t('bench.hwNote')}
              value={hwNote}
              placeholder="2x L40S TP=2"
              onChange={setHwNote}
            />
          </div>
          <div className="cmd-inline-top">
            <span className="muted-note num">kvlens-results.json</span>
            <CopyButton text={cliCommand} />
          </div>
          <pre className="code-block">
            <code>{cliCommand}</code>
          </pre>
          <p className="muted-note top-space-sm">{t('bench.outNote')}</p>
        </section>

        <section
          className={`panel${dragOver ? ' is-dragover' : ''}`}
          aria-labelledby="bench-import-h"
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            void handleFile(e.dataTransfer.files?.[0]);
          }}
        >
          <h2 id="bench-import-h">{t('bench.importTitle')}</h2>
          <p className="muted-note table-note">{t('bench.fileDropHint')}</p>

          <div className="dropzone-box">
            <input
              type="file"
              accept=".json,application/json"
              className="file-input"
              aria-label={t('bench.fileLabel')}
              onChange={(e) => {
                void handleFile(e.target.files?.[0]);
                e.target.value = '';
              }}
            />
            <div className="btn-row">
              <button type="button" className="btn" onClick={loadSample}>
                {t('bench.loadSample')}
              </button>
              {report ? (
                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    setReport(null);
                    setParseError(null);
                    setNotice(null);
                    setAppliedFp(null);
                    setSelectedExampleId('');
                  }}
                >
                  {t('common.clear')}
                </button>
              ) : null}
            </div>
          </div>

          <div className="example-picker-block">
            <SelectField
              label={t('bench.examplesLabel')}
              value={selectedExampleId}
              options={[
                { value: '', label: t('bench.examplesPlaceholder') },
                ...EXAMPLE_REPORTS.map((entry) => ({
                  value: entry.id,
                  label: t(`bench.example.${entry.id}`),
                })),
              ]}
              hint={t('bench.examplesHint')}
              onChange={(value) => {
                const entry = EXAMPLE_REPORTS.find((e) => e.id === value);
                if (entry) loadExample(entry);
              }}
            />
          </div>

          {isReading ? (
            <p className="status-banner" role="status">
              {t('bench.reading')}
            </p>
          ) : null}
          {parseError ? (
            <div className="error-banner" role="alert">
              <p>
                {t('bench.parseErrorPrefix')}
                {parseError}
              </p>
            </div>
          ) : null}
          {notice ? (
            <p className="ok-banner" role="status">
              {notice}
            </p>
          ) : null}

          {report ? (
            <div className="report-summary-block">
              <div className="report-badges">
                <Badge tone={report.synthetic ? 'warn' : 'ok'}>
                  {report.synthetic ? t('bench.syntheticBadge') : t('bench.realBadge')}
                </Badge>
                <Badge tone={isOpenLoop ? 'cache' : 'neutral'}>
                  {isOpenLoop ? t('bench.modeBadge.open') : t('bench.modeBadge.closed')}
                </Badge>
                <Badge tone="neutral">{report.schema === 'kvlens.benchmark/v2' ? 'v2' : 'v1'}</Badge>
                {existingProfile ? <Badge tone="ok">{t('bench.calibratedExisting')}</Badge> : null}
              </div>
              <dl className="meta-dl">
                <div>
                  <dt>{t('bench.meta.model')}</dt>
                  <dd>{report.model}</dd>
                </div>
                <div>
                  <dt>{t('bench.meta.endpoint')}</dt>
                  <dd className="break-all">{report.endpoint}</dd>
                </div>
                <div>
                  <dt>{t('bench.meta.hwNote')}</dt>
                  <dd>{report.hardwareNote || t('common.none')}</dd>
                </div>
                <div>
                  <dt>{t('bench.meta.shape')}</dt>
                  <dd className="num">
                    {t('bench.meta.shapeValue', {
                      i: report.config.inputTokens,
                      o: report.config.outputTokens,
                      p: report.config.sharedPrefixTokens ?? 0,
                      r: report.config.requestsPerLevel,
                    })}
                  </dd>
                </div>
              </dl>
              <div className="tp-match-row">
                <SelectField
                  label={t('bench.tpLabel')}
                  value={benchTp}
                  options={[1, 2, 4, 8, 16].map((tp) => ({
                    value: tp,
                    label: `TP=${tp}`,
                  }))}
                  onChange={(v) => setBenchTp(Number(v))}
                />
              </div>
              <p className="muted-note">
                {t('bench.targetSummary')}: {calBaseline.model.label}, {calBaseline.gpu.label},{' '}
                {calBaseline.quant.label}, KV {calBaseline.kvBytes === 1 ? 'FP8' : 'BF16'}
              </p>
            </div>
          ) : null}
        </section>
      </div>

      {!report || !calResult ? (
        <section className="panel" aria-labelledby="bench-empty-h">
          <h2 id="bench-empty-h">{t('bench.loadSample')}</h2>
          <div className="empty-state" role="status">
            <p className="empty-title">{t('bench.reportEmptyTitle')}</p>
            <p className="empty-body">{t('bench.reportEmptyBody')}</p>
            <div className="btn-row top-space-sm">
              <button type="button" className="btn" onClick={loadSample}>
                {t('bench.loadSample')}
              </button>
            </div>
          </div>
        </section>
      ) : (
        <>
          <section className="panel" aria-labelledby="bench-cal-h">
            <div className="section-head">
              <h2 id="bench-cal-h">{t('bench.calTitle')}</h2>
              <SegmentedControl
                ariaLabel={t('bench.calTitle')}
                value={calMode}
                options={[
                  { value: 'before', label: t('bench.mode.before') },
                  { value: 'after', label: t('bench.mode.after') },
                ]}
                onChange={(v) => setCalMode(v as 'before' | 'after')}
              />
            </div>

            <div className="cal-stat-strip">
              <div className="metric-cell">
                <span className="stat-label">{t('bench.tpotBias')}</span>
                <span className="stat-value num">{signFmt(tpotBias)}</span>
              </div>
              <div className="metric-cell">
                <span className="stat-label">{t('bench.ttftBias')}</span>
                <span className="stat-value num">{signFmt(ttftBias)}</span>
              </div>
            </div>

            <p className="muted-note top-space">
              {isOpenLoop ? t('bench.axisOpenNote') : t('bench.axisClosedNote')}
            </p>

            <div className="two-chart-grid">
              <LineChart
                title={isOpenLoop ? t('bench.chart.tpotOpen') : t('bench.chart.tpot')}
                series={[
                  {
                    label: t('bench.legend.measured'),
                    colorVar: 'var(--color-series-measured)',
                    values: measuredTpot,
                  },
                  {
                    label: t('bench.legend.predicted'),
                    colorVar: 'var(--color-series-predicted)',
                    values: activePoints.map((p) => p.predictedTpotMs),
                  },
                ]}
                xValues={loadX}
                categoryAxis
                height={210}
                ariaLabel={isOpenLoop ? t('bench.chart.tpotOpen') : t('bench.chart.tpot')}
              />
              <div>
                {hasReasoningSplit ? (
                  <div className="ttft-metric-bar">
                    <SegmentedControl
                      ariaLabel={t('bench.ttftMetricLabel')}
                      value={ttftMetric}
                      options={[
                        { value: 'first', label: t('bench.ttftMetric.first') },
                        { value: 'answer', label: t('bench.ttftMetric.answer') },
                      ]}
                      onChange={(v) => setTtftMetric(v as 'first' | 'answer')}
                    />
                  </div>
                ) : null}
                <LineChart
                  title={ttftChartTitle}
                  series={[
                    {
                      label: t('bench.legend.measured'),
                      colorVar: 'var(--color-series-measured)',
                      values: ttftMeasuredValues,
                    },
                    {
                      label: t('bench.legend.predicted'),
                      colorVar: 'var(--color-series-predicted)',
                      values: ttftPredictedValues,
                    },
                  ]}
                  xValues={loadX}
                  categoryAxis
                  height={210}
                  ariaLabel={ttftChartTitle}
                />
              </div>
            </div>

            <hr className="panel-divider" />

            <div className="cal-apply-grid">
              <div className="cal-params">
                <div className="cal-param-row">
                  <span className="param-name">{t('bench.calBwLabel')}</span>
                  <span className="num param-values">
                    <span>{calResult.previousBwEfficiency.toFixed(3)}</span>
                    <span className="param-sep">/</span>
                    <strong className="param-strong">
                      {calResult.hardware.bwEfficiency.toFixed(3)}
                    </strong>
                  </span>
                </div>
                <div className="cal-param-row">
                  <span className="param-name">{t('bench.calMfuLabel')}</span>
                  <span className="num param-values">
                    <span>{calResult.previousMfu.toFixed(3)}</span>
                    <span className="param-sep">/</span>
                    <strong className="param-strong">
                      {calResult.hardware.mfu.toFixed(3)}
                    </strong>
                  </span>
                </div>
                <p className="muted-note">{t('bench.applyHint')}</p>
                <p className="muted-note profile-fp-note">
                  {t('bench.profileFpLabel')}: <span className="num">{calResult.fingerprint}</span>
                </p>
              </div>
              <div className="cal-actions">
                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => {
                      const profile = createCalibrationProfile({
                        hw: calBaseline,
                        tp: benchTp,
                        bwEfficiency: calResult.hardware.bwEfficiency,
                        mfu: calResult.hardware.mfu,
                        mode: reportMode,
                        sourceCreatedAt: report.createdAt,
                      });
                      onSaveCalibrationProfile(profile);
                      setAppliedFp(profile.fingerprint);
                    }}
                  >
                    {t('bench.applyCal')}
                  </button>
                  <button
                    type="button"
                    className="btn"
                    onClick={() => {
                      onResetCalibration(calResult.fingerprint);
                      setCalBaseline({
                        ...calBaseline,
                        bwEfficiency: DEFAULT_BW_EFFICIENCY,
                        mfu: DEFAULT_MFU,
                      });
                      setAppliedFp(null);
                    }}
                  >
                    {t('bench.resetCal')}
                  </button>
                </div>
                {appliedFp !== null && appliedFp === calResult.fingerprint ? (
                  <div className="applied-confirm" role="status">
                    <p className="ok-text">{t('bench.appliedNote')}</p>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => onGoPlanner(benchTp)}
                    >
                      {t('bench.goPlanner')}
                    </button>
                  </div>
                ) : null}
              </div>
            </div>
          </section>

          <section className="panel" aria-labelledby="bench-table-h">
            <h2 id="bench-table-h">{t('bench.tableTitle')}</h2>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col" className="num">{loadColumnLabel}</th>
                    {isOpenLoop ? (
                      <th scope="col" className="num">{t('bench.col.inflight')}</th>
                    ) : null}
                    <th scope="col" className="num">{t('bench.col.req')}</th>
                    <th scope="col" className="num">{t('bench.col.err')}</th>
                    <th scope="col" className="num">{t('bench.col.rps')}</th>
                    <th scope="col" className="num">{t('bench.col.tps')}</th>
                    {!hasReasoningSplit ? (
                      <>
                        <th scope="col" className="num">{t('bench.col.ttft50')}</th>
                        <th scope="col" className="num">{t('bench.col.ttft95')}</th>
                      </>
                    ) : (
                      <>
                        <th scope="col" className="num">{t('bench.col.ttftFirst50')}</th>
                        <th scope="col" className="num">{t('bench.col.ttftAnswer50')}</th>
                        <th scope="col" className="num">{t('bench.col.reasonMean')}</th>
                      </>
                    )}
                    <th scope="col" className="num">{t('bench.col.tpot50')}</th>
                    <th scope="col" className="num">{t('bench.col.tpot95')}</th>
                  </tr>
                </thead>
                <tbody>
                  {levelRows.map((l, idx) => (
                    <tr key={`${l.concurrency}-${idx}`}>
                      <td data-label={loadColumnLabel} className="num cell-strong">
                        {isOpenLoop ? (l.offeredQps ?? l.rps) : l.concurrency}
                      </td>
                      {isOpenLoop ? (
                        <td data-label={t('bench.col.inflight')} className="num">
                          {l.concurrency}
                        </td>
                      ) : null}
                      <td data-label={t('bench.col.req')} className="num">{l.requests}</td>
                      <td data-label={t('bench.col.err')} className="num">{l.errors}</td>
                      <td data-label={t('bench.col.rps')} className="num">{l.rps.toFixed(2)}</td>
                      <td data-label={t('bench.col.tps')} className="num">
                        {l.outputTokensPerSec.toFixed(1)}
                      </td>
                      {!hasReasoningSplit ? (
                        <>
                          <td data-label={t('bench.col.ttft50')} className="num">
                            {l.ttftMs.p50.toFixed(0)}
                          </td>
                          <td data-label={t('bench.col.ttft95')} className="num">
                            {l.ttftMs.p95.toFixed(0)}
                          </td>
                        </>
                      ) : (
                        <>
                          <td
                            data-label={t('bench.col.ttftFirst50')}
                            className="num"
                          >
                            {(l.ttftFirstMs ?? l.ttftMs).p50.toFixed(0)}
                          </td>
                          <td
                            data-label={t('bench.col.ttftAnswer50')}
                            className="num"
                          >
                            {l.ttftMs.p50.toFixed(0)}
                          </td>
                          <td data-label={t('bench.col.reasonMean')} className="num">
                            {(l.reasoningTokens?.mean ?? 0).toFixed(0)}
                          </td>
                        </>
                      )}
                      <td data-label={t('bench.col.tpot50')} className="num">
                        {l.tpotMs.p50.toFixed(1)}
                      </td>
                      <td data-label={t('bench.col.tpot95')} className="num">
                        {l.tpotMs.p95.toFixed(1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {hasTopErrors ? (
              <div className="errors-block">
                <h2 className="sub-head">{t('bench.errorsTitle')}</h2>
                <ul className="error-list">
                  {levelRows.flatMap((l) =>
                    (l.topErrors ?? []).map((e, idx) => (
                      <li key={`${l.concurrency}-${idx}`}>
                        <span className="num cell-strong">C={l.concurrency}</span> ({e.count}x):{' '}
                        {e.message}
                      </li>
                    )),
                  )}
                </ul>
              </div>
            ) : null}
          </section>
        </>
      )}
    </div>
  );
}
