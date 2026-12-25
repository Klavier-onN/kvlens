import { useEffect, useId, useMemo, useState } from 'react';
import { GPUS, MODELS, WEIGHT_QUANTS, findQuant } from '../data/hardware';
import type { GpuSpec, GpuVendor, ModelSpec } from '../data/hardware';
import {
  buildCustomGpu,
  fetchModelFromHuggingFace,
  parseModelConfigJson,
} from '../data/customSpec';
import { buildLaunchCommands, planDeployment } from '../engine/planner';
import {
  findCalibrationProfile,
  findOtherTopologyProfiles,
  getCalibrationFingerprint,
} from '../engine/calibrationProfile';
import type {
  CalibrationProfilesMap,
  HardwareConfig,
  PlannerOptions,
  TpCandidatePlan,
  WorkloadConfig,
} from '../engine/types';
import { useI18n } from '../i18n';
import {
  Badge,
  CopyButton,
  SegmentedControl,
  SelectField,
  SliderField,
  TextInputField,
  ToggleRow,
} from '../components/Controls';

function formatNum(v: number, digits = 1): string {
  if (!Number.isFinite(v)) return '∞';
  return v.toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function isSafeHttpUrl(value: string | undefined): value is string {
  return Boolean(value && /^https?:\/\//i.test(value));
}

export function PlannerView({
  hw,
  onHwChange,
  workload,
  onWorkloadChange,
  plannerOptions,
  onPlannerOptionsChange,
  calibrationProfiles,
  onResetCalibration,
  customModels,
  onAddCustomModel,
  customGpus,
  onAddCustomGpu,
  focusTpRequest = null,
  onVerifyInSimulator,
}: {
  hw: HardwareConfig;
  onHwChange: (next: HardwareConfig) => void;
  workload: WorkloadConfig;
  onWorkloadChange: (next: WorkloadConfig) => void;
  plannerOptions: PlannerOptions;
  onPlannerOptionsChange: (next: PlannerOptions) => void;
  calibrationProfiles: CalibrationProfilesMap;
  onResetCalibration: (fingerprint?: string) => void;
  customModels: ModelSpec[];
  onAddCustomModel: (model: ModelSpec) => void;
  customGpus: GpuSpec[];
  onAddCustomGpu: (gpu: GpuSpec) => void;
  focusTpRequest?: { tp: number; id: number } | null;
  onVerifyInSimulator: (payload: {
    tp: number;
    avgInputTokens: number;
    avgOutputTokens: number;
    sharedPrefixTokens: number;
    maxNumSeqs: number;
    enablePrefixCaching: boolean;
    enableChunkedPrefill: boolean;
  }) => void;
}) {
  const { t } = useI18n();
  const jsonFieldId = useId();
  const [selectedTp, setSelectedTp] = useState<number | null>(null);
  const [repoOverride, setRepoOverride] = useState('');
  const [servedName, setServedName] = useState('kvlens-model');
  const [engine, setEngine] = useState<'vllm' | 'sglang'>('vllm');
  const [showAdvanced, setShowAdvanced] = useState(false);

  const [showCustomModel, setShowCustomModel] = useState(false);
  const [modelSourceMode, setModelSourceMode] = useState<'repo' | 'json'>('repo');
  const [hfRepoInput, setHfRepoInput] = useState('');
  const [jsonInput, setJsonInput] = useState('');
  const [customModelLabel, setCustomModelLabel] = useState('');
  const [modelBusy, setModelBusy] = useState(false);
  const [modelImportError, setModelImportError] = useState<string | null>(null);
  const [modelImportNotice, setModelImportNotice] = useState<string | null>(null);

  const [showCustomGpu, setShowCustomGpu] = useState(false);
  const [gpuLabel, setGpuLabel] = useState('');
  const [gpuVendor, setGpuVendor] = useState<GpuVendor>('NVIDIA');
  const [gpuMem, setGpuMem] = useState('80');
  const [gpuBw, setGpuBw] = useState('3350');
  const [gpuBf16, setGpuBf16] = useState('989');
  const [gpuInter, setGpuInter] = useState('900');
  const [gpuMaxNode, setGpuMaxNode] = useState('8');
  const [gpuFp8, setGpuFp8] = useState(true);
  const [gpuNvlink, setGpuNvlink] = useState(true);
  const [gpuImportError, setGpuImportError] = useState<string | null>(null);
  const [gpuImportNotice, setGpuImportNotice] = useState<string | null>(null);

  const result = useMemo(
    () => planDeployment(hw, workload, plannerOptions, calibrationProfiles),
    [hw, workload, plannerOptions, calibrationProfiles],
  );

  const activeTp =
    selectedTp !== null && result.candidates.some((c) => c.tp === selectedTp)
      ? selectedTp
      : (result.recommended?.tp ?? result.candidates.find((c) => c.fits)?.tp ?? 1);

  const activePlan: TpCandidatePlan =
    result.candidates.find((c) => c.tp === activeTp) ?? result.candidates[0];
  const rec = result.recommended;

  useEffect(() => {
    if (activePlan.calibrated) setShowAdvanced(true);
  }, [activePlan.calibrated]);

  useEffect(() => {
    if (focusTpRequest) setSelectedTp(focusTpRequest.tp);
  }, [focusTpRequest]);

  const modelMap = useMemo(() => {
    const map = new Map<string, ModelSpec>();
    for (const m of MODELS) map.set(m.id, m);
    for (const m of customModels) map.set(m.id, m);
    map.set(hw.model.id, hw.model);
    return map;
  }, [customModels, hw.model]);

  const gpuMap = useMemo(() => {
    const map = new Map<string, GpuSpec>();
    for (const g of GPUS) map.set(g.id, g);
    for (const g of customGpus) map.set(g.id, g);
    map.set(hw.gpu.id, hw.gpu);
    return map;
  }, [customGpus, hw.gpu]);

  const modelOptions = useMemo(
    () =>
      [...modelMap.values()].map((m) => ({
        value: m.id,
        label: MODELS.some((b) => b.id === m.id)
          ? m.label
          : `${m.label} (${t('custom.customBadge')})`,
      })),
    [modelMap, t],
  );

  const gpuOptions = useMemo(
    () =>
      [...gpuMap.values()].map((g) => ({
        value: g.id,
        label: GPUS.some((b) => b.id === g.id)
          ? g.label
          : `${g.label} (${t('custom.customBadge')})`,
      })),
    [gpuMap, t],
  );

  const activeProfile = findCalibrationProfile(calibrationProfiles, hw, activePlan.tp);
  const otherProfiles = findOtherTopologyProfiles(calibrationProfiles, hw, activePlan.tp);
  const otherTpList = [...new Set(otherProfiles.map((p) => p.tp))].sort((a, b) => a - b).join(', ');

  const handleFetchModel = async () => {
    setModelImportError(null);
    setModelImportNotice(null);
    setModelBusy(true);
    try {
      const m = await fetchModelFromHuggingFace(hfRepoInput);
      onAddCustomModel(m);
      setRepoOverride('');
      setModelImportNotice(t('custom.modelAdded', { label: m.label }));
    } catch (err) {
      setModelImportError(err instanceof Error ? err.message : String(err));
    } finally {
      setModelBusy(false);
    }
  };

  const handleParseJsonModel = () => {
    setModelImportError(null);
    setModelImportNotice(null);
    try {
      const m = parseModelConfigJson(jsonInput, {
        label: customModelLabel.trim() || undefined,
      });
      onAddCustomModel(m);
      setModelImportNotice(t('custom.modelAdded', { label: m.label }));
    } catch (err) {
      setModelImportError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleAddGpu = () => {
    setGpuImportError(null);
    setGpuImportNotice(null);
    try {
      const g = buildCustomGpu({
        label: gpuLabel,
        vendor: gpuVendor,
        memoryGB: Number(gpuMem),
        bandwidthGBs: Number(gpuBw),
        bf16Tflops: Number(gpuBf16),
        interconnectGBs: Number(gpuInter),
        maxPerNode: Number(gpuMaxNode),
        supportsFp8: gpuFp8,
        nvlink: gpuNvlink,
      });
      onAddCustomGpu(g);
      setGpuImportNotice(t('custom.gpuAdded', { label: g.label }));
    } catch (err) {
      setGpuImportError(err instanceof Error ? err.message : String(err));
    }
  };

  const commands = useMemo(
    () =>
      buildLaunchCommands(
        hw.model,
        hw.quant,
        hw,
        activePlan,
        plannerOptions,
        servedName.trim() || 'kvlens-model',
        repoOverride,
      ),
    [hw, activePlan, plannerOptions, servedName, repoOverride],
  );

  const vramTotal = Math.max(1, activePlan.gpuTotalGiB);
  const actGiB = Math.max(0, activePlan.nonKvPerGpuGiB - activePlan.weightsPerGpuGiB);
  const wPct = Math.min(100, (activePlan.weightsPerGpuGiB / vramTotal) * 100);
  const oPct = Math.min(100 - wPct, (actGiB / vramTotal) * 100);
  const kvPct = Math.max(
    0,
    Math.min(100 - wPct - oPct, (activePlan.kvPoolPerGpuGiB / vramTotal) * 100),
  );
  const freePct = Math.max(0, 100 - wPct - kvPct - oPct);

  const vramSegments = [
    {
      key: 'weights',
      label: t('planner.vram.weights'),
      value: `${formatNum(activePlan.weightsPerGpuGiB)} ${t('unit.gib')}`,
      pct: wPct,
      colorVar: 'var(--color-accent)',
    },
    {
      key: 'kv',
      label: t('planner.vram.kv'),
      value: `${formatNum(activePlan.kvPoolPerGpuGiB)} ${t('unit.gib')}`,
      pct: kvPct,
      colorVar: 'var(--color-cache)',
    },
    {
      key: 'overhead',
      label: t('planner.vram.overhead'),
      value: `${formatNum(actGiB)} ${t('unit.gib')}`,
      pct: oPct,
      colorVar: 'var(--color-ink-2)',
    },
    {
      key: 'headroom',
      label: t('planner.vram.headroom'),
      value: `${formatNum((freePct / 100) * vramTotal)} ${t('unit.gib')}`,
      pct: freePct,
      colorVar: 'var(--color-paper-3)',
    },
  ];

  const statusBadge = (c: TpCandidatePlan) => {
    if (!c.fits) return <Badge tone="error">{t('planner.badge.noFit')}</Badge>;
    if (rec && c.tp === rec.tp) return <Badge tone="accent">{t('planner.badge.recommended')}</Badge>;
    if (c.sloPass) return <Badge tone="ok">{t('planner.badge.sloPass')}</Badge>;
    if (c.meetsTargetOnPool) return <Badge tone="cache">{t('planner.badge.targetMet')}</Badge>;
    return <Badge tone="warn">{t('planner.badge.sloMiss')}</Badge>;
  };

  return (
    <div className="view-stack">
      <div className="view-head">
        <div className="view-head-copy">
          <h1>{t('planner.title')}</h1>
          <p className="lede">{t('planner.lede')}</p>
        </div>
      </div>

      <div className="planner-top-grid">
        <section className="panel" aria-labelledby="planner-config-h">
          <h2 id="planner-config-h">{t('planner.configTitle')}</h2>
          <div className="stack-fields">
            <SelectField
              label={t('planner.model')}
              value={hw.model.id}
              options={modelOptions}
              hint={
                hw.model.architecture === 'mla'
                  ? t('planner.arch.mla')
                  : hw.model.architecture === 'mha'
                    ? t('planner.arch.mha')
                    : t('planner.arch.gqa')
              }
              onChange={(id) => {
                const m = modelMap.get(id);
                if (!m) return;
                onHwChange({
                  ...hw,
                  model: m,
                  maxModelLen: Math.min(hw.maxModelLen, m.maxContext),
                });
              }}
            />

            <div className="disclosure compact-disclosure">
              <button
                type="button"
                className="disclosure-toggle"
                aria-expanded={showCustomModel}
                onClick={() => setShowCustomModel((v) => !v)}
              >
                <svg
                  className={`disclosure-chevron${showCustomModel ? ' is-open' : ''}`}
                  width="14"
                  height="14"
                  viewBox="0 0 16 16"
                  fill="none"
                  aria-hidden="true"
                >
                  <path
                    d="M4 6l4 4 4-4"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                <span>{t('custom.modelImportToggle')}</span>
              </button>
              {showCustomModel ? (
                <div className="disclosure-body stack-fields">
                  <SegmentedControl
                    ariaLabel={t('custom.modelImportToggle')}
                    value={modelSourceMode}
                    options={[
                      { value: 'repo', label: t('custom.sourceRepo') },
                      { value: 'json', label: t('custom.sourceJson') },
                    ]}
                    onChange={(v) => setModelSourceMode(v as 'repo' | 'json')}
                  />
                  {modelSourceMode === 'repo' ? (
                    <>
                      <TextInputField
                        label={t('custom.hfRepoLabel')}
                        value={hfRepoInput}
                        placeholder="Qwen/Qwen3-8B"
                        hint={t('custom.hfRepoHint')}
                        onChange={setHfRepoInput}
                      />
                      <div className="btn-row">
                        <button
                          type="button"
                          className="btn"
                          disabled={modelBusy}
                          onClick={() => void handleFetchModel()}
                        >
                          {modelBusy ? t('custom.fetching') : t('custom.fetchBtn')}
                        </button>
                      </div>
                    </>
                  ) : (
                    <>
                      <TextInputField
                        label={t('custom.optLabel')}
                        value={customModelLabel}
                        placeholder="My Custom Model"
                        onChange={setCustomModelLabel}
                      />
                      <div className="field">
                        <label htmlFor={jsonFieldId}>{t('custom.jsonLabel')}</label>
                        <textarea
                          id={jsonFieldId}
                          className="code-textarea"
                          rows={7}
                          spellCheck={false}
                          value={jsonInput}
                          placeholder='{"num_hidden_layers": 36, "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8, "max_position_embeddings": 40960}'
                          onChange={(e) => setJsonInput(e.target.value)}
                        />
                        <p className="field-hint">{t('custom.jsonHint')}</p>
                      </div>
                      <div className="btn-row">
                        <button type="button" className="btn" onClick={handleParseJsonModel}>
                          {t('custom.addJsonBtn')}
                        </button>
                      </div>
                    </>
                  )}
                  {modelImportError ? (
                    <div className="error-banner" role="alert">
                      <p>{modelImportError}</p>
                    </div>
                  ) : null}
                  {modelImportNotice ? (
                    <p className="ok-banner" role="status">
                      {modelImportNotice}
                    </p>
                  ) : null}
                </div>
              ) : null}
            </div>

            <SelectField
              label={t('planner.gpu')}
              value={hw.gpu.id}
              options={gpuOptions}
              hint={hw.gpu.noteKey ? t(`planner.gpuNote.${hw.gpu.noteKey}`) : undefined}
              onChange={(id) => {
                const g = gpuMap.get(id);
                if (g) onHwChange({ ...hw, gpu: g });
              }}
            />

            <div className="disclosure compact-disclosure">
              <button
                type="button"
                className="disclosure-toggle"
                aria-expanded={showCustomGpu}
                onClick={() => setShowCustomGpu((v) => !v)}
              >
                <svg
                  className={`disclosure-chevron${showCustomGpu ? ' is-open' : ''}`}
                  width="14"
                  height="14"
                  viewBox="0 0 16 16"
                  fill="none"
                  aria-hidden="true"
                >
                  <path
                    d="M4 6l4 4 4-4"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                <span>{t('custom.gpuImportToggle')}</span>
              </button>
              {showCustomGpu ? (
                <div className="disclosure-body stack-fields">
                  <div className="form-grid">
                    <TextInputField label={t('custom.gpuLabel')} value={gpuLabel} onChange={setGpuLabel} />
                    <SelectField
                      label={t('custom.gpuVendor')}
                      value={gpuVendor}
                      options={[
                        { value: 'NVIDIA', label: 'NVIDIA' },
                        { value: 'AMD', label: 'AMD' },
                        { value: 'Huawei', label: 'Huawei Ascend' },
                      ]}
                      onChange={(v) => setGpuVendor(v as GpuVendor)}
                    />
                    <TextInputField
                      label={t('custom.memGB')}
                      type="number"
                      value={gpuMem}
                      onChange={setGpuMem}
                    />
                    <TextInputField
                      label={t('custom.bwGBs')}
                      type="number"
                      value={gpuBw}
                      onChange={setGpuBw}
                    />
                    <TextInputField
                      label={t('custom.bf16Tflops')}
                      type="number"
                      value={gpuBf16}
                      onChange={setGpuBf16}
                    />
                    <TextInputField
                      label={t('custom.interGBs')}
                      type="number"
                      value={gpuInter}
                      onChange={setGpuInter}
                    />
                    <TextInputField
                      label={t('custom.maxPerNode')}
                      type="number"
                      value={gpuMaxNode}
                      onChange={setGpuMaxNode}
                    />
                  </div>
                  <ToggleRow label={t('custom.supportsFp8')} checked={gpuFp8} onChange={setGpuFp8} />
                  <ToggleRow label={t('custom.nvlink')} checked={gpuNvlink} onChange={setGpuNvlink} />
                  <div className="btn-row">
                    <button type="button" className="btn" onClick={handleAddGpu}>
                      {t('custom.addGpuBtn')}
                    </button>
                  </div>
                  {gpuImportError ? (
                    <div className="error-banner" role="alert">
                      <p>{gpuImportError}</p>
                    </div>
                  ) : null}
                  {gpuImportNotice ? (
                    <p className="ok-banner" role="status">
                      {gpuImportNotice}
                    </p>
                  ) : null}
                </div>
              ) : null}
            </div>

            <SliderField
              label={t('planner.gpuCount')}
              value={plannerOptions.gpuCount}
              min={1}
              max={32}
              step={1}
              unit={t('planner.cardsUnit')}
              onChange={(v) =>
                onPlannerOptionsChange({ ...plannerOptions, gpuCount: Math.round(v) })
              }
            />
            <SelectField
              label={t('planner.quant')}
              value={hw.quant.id}
              options={WEIGHT_QUANTS.map((q) => ({ value: q.id, label: q.label }))}
              onChange={(id) => onHwChange({ ...hw, quant: findQuant(id) })}
            />
            <SelectField
              label={t('planner.kvPrecision')}
              value={hw.kvBytes}
              options={[
                { value: 2, label: t('planner.kv.bf16') },
                { value: 1, label: t('planner.kv.fp8') },
              ]}
              hint={hw.kvBytes === 1 && !hw.gpu.supportsFp8 ? t('planner.kvFp8Warn') : undefined}
              onChange={(v) => onHwChange({ ...hw, kvBytes: Number(v) })}
            />
            <TextInputField
              label={t('planner.repoOverride')}
              value={repoOverride}
              placeholder={hw.model.hfRepo || 'org/model-checkpoint'}
              hint={t('planner.repoOverride.hint')}
              onChange={setRepoOverride}
            />
            <TextInputField
              label={t('planner.servedName')}
              value={servedName}
              onChange={setServedName}
            />
          </div>
        </section>

        <section className="panel conclusion-panel" aria-labelledby="planner-rec-h">
          <div className="section-head">
            <h2 id="planner-rec-h">{t('planner.resultTitle')}</h2>
            <Badge tone={activePlan.sloPass ? 'ok' : activePlan.fits ? 'warn' : 'error'}>
              {activePlan.sloPass
                ? t('planner.badge.sloPass')
                : activePlan.fits
                  ? t('planner.badge.sloMiss')
                  : t('planner.badge.noFit')}
            </Badge>
          </div>

          {rec ? (
            <div className="rec-hero">
              <div className="hero-figure-row">
                <span className="hero-figure num">TP={rec.tp}</span>
                <span className="rec-dp num">DP={rec.replicas}</span>
              </div>
              <p className="hero-caption">
                {t('planner.replicasDesc', {
                  replicas: rec.replicas,
                  total: rec.totalGpus,
                  gpu: hw.gpu.label,
                })}
              </p>
            </div>
          ) : (
            <div className="empty-state" role="status">
              <p className="empty-title">{t('planner.recEmpty')}</p>
              <p className="empty-body">{t('planner.recEmptyHint')}</p>
            </div>
          )}

          <dl className="metric-grid">
            <div className="metric-cell">
              <dt>{t('planner.stat.minTp')}</dt>
              <dd className="num">
                {result.minTpForMemory !== null ? `TP=${result.minTpForMemory}` : '-'}
              </dd>
            </div>
            <div className="metric-cell">
              <dt>{t('planner.stat.gpusForQps')}</dt>
              <dd className="num">
                {Number.isFinite(activePlan.gpusNeededForTargetQps)
                  ? `${activePlan.gpusNeededForTargetQps}`
                  : '∞'}
              </dd>
            </div>
            <div className="metric-cell">
              <dt>{t('planner.stat.poolQps')}</dt>
              <dd className="num">{activePlan.poolMaxQps.toFixed(2)}</dd>
            </div>
            <div className="metric-cell">
              <dt>{t('planner.stat.estTtft')}</dt>
              <dd className="num">
                {Number.isFinite(activePlan.estTtftMsAtTargetQps)
                  ? `${Math.round(activePlan.estTtftMsAtTargetQps)} ms`
                  : '-'}
              </dd>
            </div>
          </dl>

          <hr className="panel-divider" />

          <h2 className="sub-head">{t('planner.vramTitle')}</h2>
          <div className="stacked-bar" role="img" aria-label={t('planner.vramTitle')}>
            {vramSegments.map(
              (s) =>
                s.pct > 0.05 && (
                  <span
                    key={s.key}
                    style={{
                      flexGrow: s.pct,
                      flexBasis: 0,
                      backgroundColor: s.colorVar,
                    }}
                  />
                ),
            )}
          </div>
          <ul className="stacked-legend">
            {vramSegments.map((s) => (
              <li key={s.key} className="stacked-legend-item">
                <span className="legend-item-top">
                  <span
                    className="legend-swatch"
                    style={{ backgroundColor: s.colorVar }}
                    aria-hidden="true"
                  />
                  <span>{s.label}</span>
                </span>
                <span className="num legend-value">{s.value}</span>
              </li>
            ))}
          </ul>
          <p className="muted-note vram-caption">
            {t('planner.vram.caption', {
              u: hw.gpuMemoryUtilization.toFixed(2),
              tokens: activePlan.tokensPerReplica.toLocaleString(),
            })}
          </p>

          <div className="warn-section">
            <h2 className="sub-head">{t('planner.warnTitle')}</h2>
            {activePlan.warnings.length === 0 ? (
              <p className="muted-note">{t('planner.noWarnings')}</p>
            ) : (
              <ul className="warn-list">
                {activePlan.warnings.map((w) => (
                  <li key={w.code} className="warn-item">
                    <svg
                      className="warn-icon"
                      width="15"
                      height="15"
                      viewBox="0 0 20 20"
                      fill="none"
                      aria-hidden="true"
                    >
                      <path
                        d="M10 3L18 16.5H2L10 3Z"
                        stroke="currentColor"
                        strokeWidth="1.6"
                        strokeLinejoin="round"
                      />
                      <path
                        d="M10 8V11.5"
                        stroke="currentColor"
                        strokeWidth="1.6"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                      <circle cx="10" cy="14" r="0.9" fill="currentColor" />
                    </svg>
                    <span>{t(`warn.${w.code}`, { param: w.param ?? '' })}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div className="verify-action-block">
            <div className="btn-row">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() =>
                  onVerifyInSimulator({
                    tp: activePlan.tp,
                    avgInputTokens: workload.avgInputTokens,
                    avgOutputTokens: workload.avgOutputTokens,
                    sharedPrefixTokens: workload.sharedPrefixTokens,
                    maxNumSeqs: activePlan.suggestedMaxNumSeqs,
                    enablePrefixCaching: plannerOptions.enablePrefixCaching,
                    enableChunkedPrefill: plannerOptions.enableChunkedPrefill,
                  })
                }
              >
                {t('planner.verifyInSim')}
              </button>
            </div>
            <p className="muted-note">
              {t('planner.selectedForCmd', { tp: activePlan.tp })}
            </p>
          </div>
        </section>
      </div>

      <section className="panel" aria-labelledby="planner-table-h">
        <div className="section-head">
          <h2 id="planner-table-h">{t('planner.tableTitle')}</h2>
        </div>
        <p className="muted-note table-note">{t('planner.tableHint')}</p>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">{t('planner.col.tp')}</th>
                <th scope="col" className="num">{t('planner.col.replicas')}</th>
                <th scope="col" className="num">{t('planner.col.wGpu')}</th>
                <th scope="col" className="num">{t('planner.col.kvTokens')}</th>
                <th scope="col" className="num">{t('planner.col.conc')}</th>
                <th scope="col" className="num">{t('planner.col.tpot')}</th>
                <th scope="col" className="num">{t('planner.col.ttft')}</th>
                <th scope="col" className="num">{t('planner.col.qps')}</th>
                <th scope="col" className="num">{t('planner.col.needGpus')}</th>
                <th scope="col">{t('planner.col.status')}</th>
              </tr>
            </thead>
            <tbody>
              {result.candidates.map((c) => (
                <tr
                  key={c.tp}
                  className={c.tp === activeTp ? 'is-selected-row' : ''}
                  onClick={() => setSelectedTp(c.tp)}
                >
                  <td data-label={t('planner.col.tp')}>
                    <button
                      type="button"
                      className={`tp-pick${c.tp === activeTp ? ' is-active' : ''}`}
                      aria-pressed={c.tp === activeTp}
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelectedTp(c.tp);
                      }}
                    >
                      TP={c.tp}
                    </button>
                  </td>
                  <td data-label={t('planner.col.replicas')} className="num">
                    {c.replicas}
                  </td>
                  <td data-label={t('planner.col.wGpu')} className="num">
                    {formatNum(c.weightsPerGpuGiB)} {t('unit.gib')}
                  </td>
                  <td data-label={t('planner.col.kvTokens')} className="num">
                    {c.tokensPerReplica.toLocaleString()}
                  </td>
                  <td data-label={t('planner.col.conc')} className="num">
                    {c.maxConcurrentSteady}
                  </td>
                  <td data-label={t('planner.col.tpot')} className="num">
                    {formatNum(c.tpotUnderLoadMs, 1)} ms
                  </td>
                  <td data-label={t('planner.col.ttft')} className="num">
                    {Number.isFinite(c.estTtftMsAtTargetQps)
                      ? `${Math.round(c.estTtftMsAtTargetQps)} ms`
                      : '-'}
                  </td>
                  <td data-label={t('planner.col.qps')} className="num">
                    {c.poolMaxQps.toFixed(2)}
                  </td>
                  <td data-label={t('planner.col.needGpus')} className="num">
                    {Number.isFinite(c.gpusNeededForTargetQps)
                      ? c.gpusNeededForTargetQps
                      : '∞'}
                  </td>
                  <td data-label={t('planner.col.status')}>{statusBadge(c)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="planner-mid-grid">
        <section className="panel" aria-labelledby="planner-workload-h">
          <h2 id="planner-workload-h">{t('planner.workloadTitle')}</h2>
          <div className="toggle-list compact-toggles">
            <ToggleRow
              label={t('planner.enablePrefix')}
              checked={plannerOptions.enablePrefixCaching}
              onChange={(v) =>
                onPlannerOptionsChange({ ...plannerOptions, enablePrefixCaching: v })
              }
            />
            <ToggleRow
              label={t('planner.enableChunked')}
              checked={plannerOptions.enableChunkedPrefill}
              onChange={(v) =>
                onPlannerOptionsChange({ ...plannerOptions, enableChunkedPrefill: v })
              }
            />
          </div>

          <div className="form-grid top-space">
            <SliderField
              label={t('planner.avgInput')}
              value={workload.avgInputTokens}
              min={128}
              max={8192}
              step={128}
              onChange={(v) => onWorkloadChange({ ...workload, avgInputTokens: v })}
            />
            <SliderField
              label={t('planner.avgOutput')}
              value={workload.avgOutputTokens}
              min={32}
              max={2048}
              step={32}
              onChange={(v) => onWorkloadChange({ ...workload, avgOutputTokens: v })}
            />
            <SliderField
              label={t('planner.sharedPrefix')}
              value={workload.sharedPrefixTokens}
              min={0}
              max={8192}
              step={64}
              onChange={(v) => onWorkloadChange({ ...workload, sharedPrefixTokens: v })}
            />
            <SliderField
              label={t('planner.targetQps')}
              value={workload.targetQps}
              min={0.5}
              max={200}
              step={0.5}
              onChange={(v) => onWorkloadChange({ ...workload, targetQps: v })}
            />
            <SliderField
              label={t('planner.sloTtft')}
              value={workload.sloTtftMs}
              min={100}
              max={5000}
              step={50}
              onChange={(v) => onWorkloadChange({ ...workload, sloTtftMs: v })}
            />
            <SliderField
              label={t('planner.sloTpot')}
              value={workload.sloTpotMs}
              min={5}
              max={200}
              step={5}
              onChange={(v) => onWorkloadChange({ ...workload, sloTpotMs: v })}
            />
            <SliderField
              label={t('planner.maxModelLen')}
              value={Math.min(hw.maxModelLen, 131072)}
              min={2048}
              max={131072}
              step={2048}
              onChange={(v) => onHwChange({ ...hw, maxModelLen: v })}
            />
            <SliderField
              label={t('planner.maxNumSeqs')}
              value={workload.maxNumSeqs}
              min={8}
              max={512}
              step={8}
              onChange={(v) => onWorkloadChange({ ...workload, maxNumSeqs: v })}
            />
          </div>

          <div className="disclosure">
            <button
              type="button"
              className="disclosure-toggle"
              aria-expanded={showAdvanced}
              onClick={() => setShowAdvanced((v) => !v)}
            >
              <svg
                className={`disclosure-chevron${showAdvanced ? ' is-open' : ''}`}
                width="14"
                height="14"
                viewBox="0 0 16 16"
                fill="none"
                aria-hidden="true"
              >
                <path
                  d="M4 6l4 4 4-4"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              <span>{t('planner.advSummary')}</span>
            </button>
            {showAdvanced ? (
              <div className="disclosure-body">
                {activePlan.calibrated && activeProfile ? (
                  <div className="calibration-profile-block">
                    <div className="calibrated-banner">
                      <Badge tone="ok">{t('planner.calibratedBadge')}</Badge>
                      <button
                        type="button"
                        className="btn"
                        onClick={() =>
                          onResetCalibration(getCalibrationFingerprint(hw, activePlan.tp))
                        }
                      >
                        {t('common.restoreDefault')}
                      </button>
                    </div>
                    <p className="muted-note top-space-sm">
                      {t('planner.calibratedScope', { fp: activeProfile.fingerprint })}
                    </p>
                  </div>
                ) : otherProfiles.length > 0 ? (
                  <div className="status-banner" role="status">
                    {t('planner.otherProfileHint', {
                      tps: otherTpList,
                      tp: activePlan.tp,
                    })}
                  </div>
                ) : null}
                <p className="muted-note top-space">{t('planner.manualSlidersHint')}</p>
                <div className="form-grid top-space">
                  <SliderField
                    label={t('planner.memUtil')}
                    value={hw.gpuMemoryUtilization}
                    min={0.7}
                    max={0.98}
                    step={0.01}
                    formatValue={(v) => v.toFixed(2)}
                    onChange={(v) => onHwChange({ ...hw, gpuMemoryUtilization: v })}
                  />
                  <SliderField
                    label={t('planner.actOverhead')}
                    value={hw.activationOverheadGiB}
                    min={0.5}
                    max={8}
                    step={0.5}
                    formatValue={(v) => v.toFixed(1)}
                    onChange={(v) => onHwChange({ ...hw, activationOverheadGiB: v })}
                  />
                  <SliderField
                    label={t('planner.bwEff')}
                    value={hw.bwEfficiency}
                    min={0.2}
                    max={0.98}
                    step={0.01}
                    formatValue={(v) => v.toFixed(2)}
                    onChange={(v) => onHwChange({ ...hw, bwEfficiency: v })}
                  />
                  <SliderField
                    label={t('planner.mfu')}
                    value={hw.mfu}
                    min={0.05}
                    max={0.95}
                    step={0.01}
                    formatValue={(v) => v.toFixed(2)}
                    onChange={(v) => onHwChange({ ...hw, mfu: v })}
                  />
                </div>
              </div>
            ) : null}
          </div>
        </section>

        <section className="panel" aria-labelledby="planner-cmd-h">
          <div className="cmd-topline">
            <h2 id="planner-cmd-h">{t('planner.cmdTitle')}</h2>
            <div className="cmd-actions">
              <SegmentedControl
                ariaLabel={t('planner.cmdTitle')}
                value={engine}
                options={[
                  { value: 'vllm', label: 'vLLM' },
                  { value: 'sglang', label: 'SGLang' },
                ]}
                onChange={(v) => setEngine(v as 'vllm' | 'sglang')}
              />
              <CopyButton text={engine === 'vllm' ? commands.vllm : commands.sglang} />
            </div>
          </div>
          <pre className="code-block">
            <code>{engine === 'vllm' ? commands.vllm : commands.sglang}</code>
          </pre>
          <div className="cmd-notes">
            <p className="muted-note">{t('planner.selectedForCmd', { tp: activePlan.tp })}</p>
            {hw.quant.id === 'int4' ? (
              <p className="warn-note">{t('planner.cmd.int4Note')}</p>
            ) : null}
            {hw.model.nativeFp8 && hw.quant.id === 'fp8' ? (
              <p className="muted-note">{t('planner.cmd.nativeFp8Note')}</p>
            ) : null}
            {isSafeHttpUrl(hw.model.sourceUrl) ? (
              <a
                className="text-link"
                href={hw.model.sourceUrl}
                target="_blank"
                rel="noreferrer"
              >
                {t('planner.configSource')}
              </a>
            ) : null}
            {isSafeHttpUrl(hw.gpu.sourceUrl) ? (
              <a
                className="text-link"
                href={hw.gpu.sourceUrl}
                target="_blank"
                rel="noreferrer"
              >
                {t('planner.gpuSpecSource')}
              </a>
            ) : null}
          </div>
        </section>
      </div>
    </div>
  );
}
