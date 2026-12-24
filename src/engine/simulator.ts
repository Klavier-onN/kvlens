import { GB } from './memory';
import {
  getKvBytesPerGpuToken,
  getKvPoolBytesPerGpu,
  getWeightsPerGpuBytes,
} from './memory';
import { getEffectivePrefillFlopsPerSec } from './planner';
import type { HardwareConfig } from './types';

export const BLOCK_SIZE = 16;

export const BLOCK_FREE = 0;
export const BLOCK_CACHE_EVICTABLE = 1;
export const BLOCK_PREFIX_SHARED = 2;
export const BLOCK_PRIVATE_PREFILL = 3;
export const BLOCK_PRIVATE_DECODE = 4;

export type TrafficPattern = 'poisson' | 'burst';

export interface SimulatorConfig {
  hardware: HardwareConfig;
  tp: number;
  arrivalRate: number;
  avgInputTokens: number;
  avgOutputTokens: number;
  sharedPrefixTokens: number;
  templates: number;
  maxNumSeqs: number;
  maxNumBatchedTokens: number;
  enableChunkedPrefill: boolean;
  enablePrefixCaching: boolean;
  enablePreemption: boolean;
  trafficPattern: TrafficPattern;
  seed: number;
}

export interface ActiveRequestView {
  id: number;
  state: 'waiting' | 'prefill' | 'decode';
  promptTokens: number;
  computedPromptTokens: number;
  generatedTokens: number;
  maxOutputTokens: number;
  cachedTokens: number;
  blocksCount: number;
  waitMs: number;
  ttftMs: number | null;
  preemptions: number;
}

export interface SimulatorHistoryPoint {
  t: number;
  tps: number;
  tpotMs: number;
  ttftMs: number;
  kvUsage: number;
  running: number;
  waiting: number;
}

export interface SimulatorSnapshot {
  simTimeMs: number;
  runningCount: number;
  prefillCount: number;
  decodeCount: number;
  waitingCount: number;
  completedCount: number;
  abortedCount: number;
  preemptions: number;
  droppedArrivals: number;

  totalBlocks: number;
  freeBlocks: number;
  evictableCachedBlocks: number;
  sharedActiveBlocks: number;
  privatePrefillBlocks: number;
  privateDecodeBlocks: number;
  usedKvRatio: number;

  throughputTokensPerSec: number;
  tpotMeanMs: number;
  tpotP95Ms: number;
  ttftP50Ms: number;
  ttftP95Ms: number;
  avgQueueWaitMs: number;
  windowPrefixHitRate: number;
  cumulativePrefixHitRate: number;

  activeRequests: ActiveRequestView[];
  history: SimulatorHistoryPoint[];
  blockStates: Uint8Array;
}

interface SimRequest {
  id: number;
  templateId: number;
  arrivalMs: number;
  promptTokens: number;
  maxOutputTokens: number;
  computedPromptTokens: number;
  generatedTokens: number;
  tokensGeneratedTotal: number;
  blocks: number[];
  firstTokenMs: number | null;
  lastTokenMs: number | null;
  preemptions: number;
  lastCachedTokens: number;
  lastPrefillTokens: number;
  blocksDirty: boolean;
  committedThisStep: boolean;
}

const MAX_WAITING = 1200;
const WINDOW_MS = 8000;
const HISTORY_INTERVAL_MS = 250;
const HISTORY_CAPACITY = 240;

class TimedRing {
  private times: Float64Array;
  private values: Float64Array;
  private cursor = 0;
  private count = 0;

  constructor(capacity = 32768) {
    this.times = new Float64Array(capacity);
    this.values = new Float64Array(capacity);
  }

  clear(): void {
    this.cursor = 0;
    this.count = 0;
  }

  push(t: number, value: number): void {
    this.times[this.cursor] = t;
    this.values[this.cursor] = value;
    this.cursor = (this.cursor + 1) % this.times.length;
    if (this.count < this.times.length) this.count += 1;
  }

  entries(now: number, windowMs: number): { t: number; v: number }[] {
    const cutoff = now - windowMs;
    const out: { t: number; v: number }[] = [];
    const cap = this.times.length;
    for (let i = 0; i < this.count; i += 1) {
      const idx = (this.cursor - 1 - i + cap * 2) % cap;
      const t = this.times[idx];
      if (t < cutoff) break;
      out.push({ t, v: this.values[idx] });
    }
    return out;
  }

  mean(now: number, windowMs: number, fallback = 0): number {
    const cutoff = now - windowMs;
    let sum = 0;
    let n = 0;
    const cap = this.times.length;
    for (let i = 0; i < this.count; i += 1) {
      const idx = (this.cursor - 1 - i + cap * 2) % cap;
      if (this.times[idx] < cutoff) break;
      sum += this.values[idx];
      n += 1;
    }
    return n > 0 ? sum / n : fallback;
  }

  sum(now: number, windowMs: number): number {
    const cutoff = now - windowMs;
    let sum = 0;
    const cap = this.times.length;
    for (let i = 0; i < this.count; i += 1) {
      const idx = (this.cursor - 1 - i + cap * 2) % cap;
      if (this.times[idx] < cutoff) break;
      sum += this.values[idx];
    }
    return sum;
  }

  percentiles(now: number, windowMs: number, ps: number[], fallback = 0): number[] {
    const cutoff = now - windowMs;
    const vals: number[] = [];
    const cap = this.times.length;
    for (let i = 0; i < this.count; i += 1) {
      const idx = (this.cursor - 1 - i + cap * 2) % cap;
      if (this.times[idx] < cutoff) break;
      vals.push(this.values[idx]);
    }
    if (vals.length === 0) return ps.map(() => fallback);
    vals.sort((a, b) => a - b);
    return ps.map((p) => {
      const idx = Math.min(vals.length - 1, Math.max(0, Math.ceil(p * vals.length) - 1));
      return vals[idx];
    });
  }
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class InferenceSimulator {
  private cfg: SimulatorConfig;
  readonly blockSize = BLOCK_SIZE;
  totalBlocks = 0;
  blockStates = new Uint8Array(0);

  private blockRefs = new Uint32Array(0);
  private blockReady = new Uint8Array(0);
  private freeStack: number[] = [];
  private lruEvictable = new Map<number, true>();
  private keyToBlock = new Map<string, number>();
  private blockIdToKey = new Map<number, string>();

  private waiting: SimRequest[] = [];
  private running: SimRequest[] = [];
  private futureArrivals: SimRequest[] = [];
  private arrivalHead = 0;
  private nextScheduleMs = 5;
  private nextBurstMs = 40;
  private rng: () => number;
  private nextId = 1;

  simTimeMs = 0;
  completedCount = 0;
  abortedCount = 0;
  preemptions = 0;
  droppedArrivals = 0;
  cumulativePromptTokens = 0;
  cumulativeCachedTokens = 0;

  private ttftRing = new TimedRing();
  private itlRing = new TimedRing();
  private tokenRing = new TimedRing(65536);
  private promptArrivalRing = new TimedRing(32768);
  private cachedArrivalRing = new TimedRing(32768);
  private history: SimulatorHistoryPoint[] = [];
  private nextSampleMs = 0;

  constructor(config: SimulatorConfig) {
    this.cfg = structuredClone(config);
    this.rng = mulberry32(config.seed);
    this.initializeBlockPool();
    this.nextSampleMs = HISTORY_INTERVAL_MS;
    this.ensureScheduleUntil(5000);
  }

  get config(): SimulatorConfig {
    return this.cfg;
  }

  updateConfig(next: SimulatorConfig): void {
    const prev = this.cfg;
    const prevPoolKey = this.poolGeometryKey();
    const wasPrefixCaching = prev.enablePrefixCaching;
    const arrivalShapeChanged =
      prev.arrivalRate !== next.arrivalRate ||
      prev.trafficPattern !== next.trafficPattern ||
      prev.avgInputTokens !== next.avgInputTokens ||
      prev.avgOutputTokens !== next.avgOutputTokens ||
      prev.sharedPrefixTokens !== next.sharedPrefixTokens ||
      prev.templates !== next.templates;

    this.cfg = structuredClone(next);
    const nextPoolKey = this.poolGeometryKey();

    if (prevPoolKey !== nextPoolKey) {
      this.reset();
      return;
    }
    if (arrivalShapeChanged) {
      this.futureArrivals = [];
      this.arrivalHead = 0;
      this.nextScheduleMs = this.simTimeMs + 1;
      this.nextBurstMs = this.simTimeMs + 20;
    }
    if (wasPrefixCaching && !next.enablePrefixCaching) {
      for (const blockId of [...this.lruEvictable.keys()]) {
        this.evictCachedBlock(blockId);
      }
    }
  }

  reset(): void {
    this.rng = mulberry32(this.cfg.seed);
    this.initializeBlockPool();
    this.waiting = [];
    this.running = [];
    this.futureArrivals = [];
    this.arrivalHead = 0;
    this.nextScheduleMs = 5;
    this.nextBurstMs = 40;
    this.nextId = 1;
    this.simTimeMs = 0;
    this.completedCount = 0;
    this.abortedCount = 0;
    this.preemptions = 0;
    this.droppedArrivals = 0;
    this.cumulativePromptTokens = 0;
    this.cumulativeCachedTokens = 0;
    this.ttftRing.clear();
    this.itlRing.clear();
    this.tokenRing.clear();
    this.promptArrivalRing.clear();
    this.cachedArrivalRing.clear();
    this.history = [];
    this.nextSampleMs = HISTORY_INTERVAL_MS;
    this.ensureScheduleUntil(5000);
  }

  private poolGeometryKey(): string {
    const hw = this.cfg.hardware;
    return [
      hw.gpu.id,
      hw.gpu.memoryGB,
      hw.model.id,
      hw.model.layers,
      hw.model.kvHeads,
      hw.model.headDim,
      hw.model.kvLoraRank ?? 0,
      hw.quant.id,
      hw.kvBytes,
      hw.gpuMemoryUtilization,
      hw.activationOverheadGiB,
      this.cfg.tp,
    ].join('|');
  }

  private initializeBlockPool(): void {
    const hw = this.cfg.hardware;
    const kvPoolBytes = getKvPoolBytesPerGpu(hw, this.cfg.tp);
    const kvBytesPerGpuToken = getKvBytesPerGpuToken(hw.model, hw.kvBytes, this.cfg.tp);
    const rawBlocks = Math.floor(kvPoolBytes / Math.max(1, kvBytesPerGpuToken * BLOCK_SIZE));
    this.totalBlocks = Math.max(64, Math.min(2_000_000, rawBlocks));

    this.blockStates = new Uint8Array(this.totalBlocks);
    this.blockRefs = new Uint32Array(this.totalBlocks);
    this.blockReady = new Uint8Array(this.totalBlocks);
    this.freeStack = [];
    for (let i = this.totalBlocks - 1; i >= 0; i -= 1) {
      this.freeStack.push(i);
    }
    this.lruEvictable.clear();
    this.keyToBlock.clear();
    this.blockIdToKey.clear();
  }

  private makeRequest(arrivalMs: number): SimRequest {
    const r = this.rng;
    const maxModelLen = Math.max(128, this.cfg.hardware.maxModelLen);
    const rawPrompt = this.cfg.avgInputTokens * (0.75 + r() * 0.5);
    const promptTokens = Math.max(
      16,
      Math.min(Math.floor(maxModelLen * 0.85), Math.round(rawPrompt)),
    );
    const rawOut = this.cfg.avgOutputTokens * (0.5 + r());
    const maxOutputTokens = Math.max(
      8,
      Math.min(maxModelLen - promptTokens, Math.round(rawOut)),
    );
    const templates = Math.max(1, this.cfg.templates);
    return {
      id: this.nextId++,
      templateId: Math.floor(r() * templates) % templates,
      arrivalMs,
      promptTokens,
      maxOutputTokens,
      computedPromptTokens: 0,
      generatedTokens: 0,
      tokensGeneratedTotal: 0,
      blocks: [],
      firstTokenMs: null,
      lastTokenMs: null,
      preemptions: 0,
      lastCachedTokens: 0,
      lastPrefillTokens: 0,
      blocksDirty: false,
      committedThisStep: false,
    };
  }

  private ensureScheduleUntil(untilMs: number): void {
    if (this.cfg.trafficPattern === 'poisson') {
      const meanMs = 1000 / Math.max(0.05, this.cfg.arrivalRate);
      while (this.nextScheduleMs <= untilMs) {
        const req = this.makeRequest(this.nextScheduleMs);
        this.futureArrivals.push(req);
        const u = Math.min(0.999999, Math.max(0.000001, this.rng()));
        this.nextScheduleMs += -Math.log(1 - u) * meanMs;
      }
      return;
    }

    const burstPeriodMs = 8000;
    while (this.nextBurstMs <= untilMs) {
      const count = Math.min(600, Math.max(4, Math.round(this.cfg.arrivalRate * (burstPeriodMs / 1000))));
      const batch: SimRequest[] = [];
      for (let i = 0; i < count; i += 1) {
        batch.push(this.makeRequest(this.nextBurstMs + this.rng() * 350));
      }
      batch.sort((a, b) => a.arrivalMs - b.arrivalMs);
      const tail = this.futureArrivals.slice(this.arrivalHead);
      tail.push(...batch);
      tail.sort((a, b) => a.arrivalMs - b.arrivalMs);
      this.futureArrivals = tail;
      this.arrivalHead = 0;
      this.nextBurstMs += burstPeriodMs;
    }
  }

  private emitArrivalsUpTo(t: number): void {
    this.ensureScheduleUntil(t + 2000);
    while (
      this.arrivalHead < this.futureArrivals.length &&
      this.futureArrivals[this.arrivalHead].arrivalMs <= t
    ) {
      const req = this.futureArrivals[this.arrivalHead];
      this.arrivalHead += 1;
      if (this.waiting.length >= MAX_WAITING) {
        this.droppedArrivals += 1;
      } else {
        this.waiting.push(req);
      }
    }
    if (this.arrivalHead > 1024) {
      this.futureArrivals.splice(0, this.arrivalHead);
      this.arrivalHead = 0;
    }
  }

  private evictCachedBlock(blockId: number): void {
    this.lruEvictable.delete(blockId);
    const key = this.blockIdToKey.get(blockId);
    if (key !== undefined) this.keyToBlock.delete(key);
    this.blockIdToKey.delete(blockId);
    this.blockRefs[blockId] = 0;
    this.blockStates[blockId] = BLOCK_FREE;
    this.freeStack.push(blockId);
  }

  private reclaimEvictableTo(count: number): void {
    while (this.freeStack.length < count && this.lruEvictable.size > 0) {
      const oldest = this.lruEvictable.keys().next().value as number;
      this.evictCachedBlock(oldest);
    }
  }

  private prefixKey(templateId: number, blockIndex: number): string {
    return `${templateId}:${blockIndex}`;
  }

  private previewPrefixIds(req: SimRequest): number[] {
    if (!this.cfg.enablePrefixCaching || this.cfg.sharedPrefixTokens < BLOCK_SIZE) return [];
    const maxFullBlocks = Math.floor(
      Math.min(req.promptTokens, this.cfg.sharedPrefixTokens) / BLOCK_SIZE,
    );
    const ids: number[] = [];
    for (let i = 0; i < maxFullBlocks; i += 1) {
      const blockId = this.keyToBlock.get(this.prefixKey(req.templateId, i));
      if (blockId === undefined || this.blockReady[blockId] !== 1) break;
      ids.push(blockId);
    }
    return ids;
  }

  private attachPrefixBlocks(req: SimRequest, ids: number[]): void {
    for (const b of ids) {
      if (this.blockRefs[b] === 0) {
        this.lruEvictable.delete(b);
      }
      this.blockRefs[b] += 1;
      this.blockStates[b] = BLOCK_PREFIX_SHARED;
      req.blocks.push(b);
    }
    req.computedPromptTokens = ids.length * BLOCK_SIZE;
    req.lastCachedTokens = req.computedPromptTokens;
  }

  private pushPrivateBlocks(req: SimRequest, count: number): void {
    for (let i = 0; i < count; i += 1) {
      const logicalIndex = req.blocks.length;
      const b = this.freeStack.pop();
      if (b === undefined) return;
      this.blockRefs[b] = 1;
      this.blockReady[b] = 0;
      this.blockStates[b] =
        req.computedPromptTokens < req.promptTokens
          ? BLOCK_PRIVATE_PREFILL
          : BLOCK_PRIVATE_DECODE;
      req.blocks.push(b);

      // Register full shared-prefix blocks by hash immediately (like vLLM's block pool),
      // but only allow reuse once all tokens in the block have been computed.
      const blockEndToken = (logicalIndex + 1) * BLOCK_SIZE;
      if (
        this.cfg.enablePrefixCaching &&
        blockEndToken <= Math.min(req.promptTokens, this.cfg.sharedPrefixTokens)
      ) {
        const key = this.prefixKey(req.templateId, logicalIndex);
        if (!this.keyToBlock.has(key)) {
          this.keyToBlock.set(key, b);
          this.blockIdToKey.set(b, key);
        }
      }
    }
    req.blocksDirty = true;
  }

  private markComputedBlocksReady(req: SimRequest): void {
    if (!this.cfg.enablePrefixCaching || req.lastPrefillTokens <= 0) return;
    for (let i = 0; i < req.blocks.length; i += 1) {
      const b = req.blocks[i];
      const key = this.blockIdToKey.get(b);
      if (key === undefined || this.blockReady[b] === 1) continue;
      const blockEndToken = (i + 1) * BLOCK_SIZE;
      if (blockEndToken <= req.computedPromptTokens) {
        this.blockReady[b] = 1;
      }
    }
  }

  private releaseBlocks(req: SimRequest): void {
    for (const b of req.blocks) {
      if (this.blockRefs[b] > 0) this.blockRefs[b] -= 1;
      if (this.blockRefs[b] === 0) {
        if (
          this.blockIdToKey.has(b) &&
          this.cfg.enablePrefixCaching &&
          this.blockReady[b] === 1
        ) {
          this.blockStates[b] = BLOCK_CACHE_EVICTABLE;
          this.lruEvictable.delete(b);
          this.lruEvictable.set(b, true);
        } else {
          const key = this.blockIdToKey.get(b);
          if (key !== undefined && this.keyToBlock.get(key) === b) {
            this.keyToBlock.delete(key);
          }
          this.blockIdToKey.delete(b);
          this.blockReady[b] = 0;
          this.blockStates[b] = BLOCK_FREE;
          this.freeStack.push(b);
        }
      }
    }
    req.blocks = [];
  }

  private removeFromRunning(req: SimRequest): void {
    const idx = this.running.indexOf(req);
    if (idx >= 0) this.running.splice(idx, 1);
  }

  private preemptRequest(req: SimRequest): void {
    this.releaseBlocks(req);
    this.removeFromRunning(req);
    req.promptTokens += req.generatedTokens;
    req.generatedTokens = 0;
    req.computedPromptTokens = 0;
    req.lastPrefillTokens = 0;
    req.preemptions += 1;
    req.committedThisStep = false;
    this.preemptions += 1;
    this.waiting.unshift(req);
  }

  private abortRequest(req: SimRequest): void {
    this.releaseBlocks(req);
    this.removeFromRunning(req);
    this.abortedCount += 1;
  }

  private allocateAdditionalBlocks(
    req: SimRequest,
    targetKvTokens: number,
  ): boolean {
    const neededBlocks = Math.ceil(targetKvTokens / BLOCK_SIZE);
    const additional = neededBlocks - req.blocks.length;
    if (additional <= 0) return true;

    this.reclaimEvictableTo(additional);
    if (this.freeStack.length < additional && this.cfg.enablePreemption) {
      const victims = this.running
        .filter((r) => !r.committedThisStep && r !== req)
        .sort((a, b) => (b.arrivalMs - a.arrivalMs) || (b.id - a.id));
      for (const victim of victims) {
        this.preemptRequest(victim);
        this.reclaimEvictableTo(additional);
        if (this.freeStack.length >= additional) break;
      }
    }
    if (this.freeStack.length < additional) return false;
    this.pushPrivateBlocks(req, additional);
    return true;
  }

  private admitWaiting(req: SimRequest): { cachedIds: number[]; remainingPrompt: number } {
    const cachedIds = this.previewPrefixIds(req);
    this.attachPrefixBlocks(req, cachedIds);

    const idx = this.waiting.indexOf(req);
    if (idx >= 0) this.waiting.splice(idx, 1);
    this.running.push(req);

    const totalPromptTokensArrived = req.promptTokens;
    this.cumulativePromptTokens += totalPromptTokensArrived;
    this.cumulativeCachedTokens += req.lastCachedTokens;
    this.promptArrivalRing.push(this.simTimeMs, totalPromptTokensArrived);
    this.cachedArrivalRing.push(this.simTimeMs, req.lastCachedTokens);

    return { cachedIds, remainingPrompt: req.promptTokens - req.computedPromptTokens };
  }

  private canAffordAdmissionFromPreview(cachedIds: number[], targetTokens: number): boolean {
    const totalBlocksNeeded = Math.ceil(targetTokens / BLOCK_SIZE);
    const privateBlocksNeeded = Math.max(0, totalBlocksNeeded - cachedIds.length);
    return this.freeStack.length + this.lruEvictable.size >= privateBlocksNeeded;
  }

  advanceBy(durationMs: number): void {
    if (durationMs <= 0) return;
    const targetEnd = this.simTimeMs + durationMs;
    let steps = 0;
    const maxSteps = 60000;

    while (this.simTimeMs < targetEnd - 1e-6 && steps < maxSteps) {
      this.emitArrivalsUpTo(this.simTimeMs);

      if (this.running.length === 0) {
        // Admit from waiting or fast-forward idle engine time to next arrival.
        const nextArrivalTime =
          this.arrivalHead < this.futureArrivals.length
            ? this.futureArrivals[this.arrivalHead].arrivalMs
            : Infinity;
        if (this.waiting.length === 0 && nextArrivalTime > this.simTimeMs) {
          const jumpTo = Math.min(targetEnd, nextArrivalTime);
          this.simTimeMs = jumpTo;
          this.recordHistorySamples();
          if (this.simTimeMs >= targetEnd - 1e-6) break;
          continue;
        }
      }

      const advancedMs = this.runOneIteration();
      this.simTimeMs += advancedMs;
      this.recordHistorySamples();
      steps += 1;
    }

    if (steps >= maxSteps && this.simTimeMs < targetEnd) {
      // Safety valve: finish wall window with arrivals accounted for.
      this.simTimeMs = targetEnd;
    }
  }

  private recordHistorySamples(): void {
    while (this.nextSampleMs <= this.simTimeMs) {
      const snap = this.computeWindowMetrics(this.nextSampleMs);
      this.history.push({
        t: this.nextSampleMs,
        tps: snap.tps,
        tpotMs: snap.tpot,
        ttftMs: snap.ttft,
        kvUsage: this.usedKvRatio(),
        running: this.running.length,
        waiting: this.waiting.length,
      });
      if (this.history.length > HISTORY_CAPACITY) {
        this.history.splice(0, this.history.length - HISTORY_CAPACITY);
      }
      this.nextSampleMs += HISTORY_INTERVAL_MS;
    }
  }

  private runOneIteration(): number {
    const cfg = this.cfg;
    const budget = Math.max(16, Math.round(cfg.maxNumBatchedTokens));

    const prefillRunning = this.running
      .filter((r) => r.computedPromptTokens < r.promptTokens)
      .sort((a, b) => a.arrivalMs - b.arrivalMs);
    const decodeRunning = this.running
      .filter((r) => r.computedPromptTokens >= r.promptTokens)
      .sort((a, b) => a.arrivalMs - b.arrivalMs);

    const prefillPlan = new Map<SimRequest, number>();
    const scheduledDecodeList: SimRequest[] = [];
    let prefillTokensPlanned = 0;

    if (cfg.enableChunkedPrefill) {
      scheduledDecodeList.push(...decodeRunning.slice(0, budget));
      let prefillBudget = Math.max(0, budget - scheduledDecodeList.length);

      for (const req of prefillRunning) {
        if (prefillBudget <= 0) break;
        const remaining = req.promptTokens - req.computedPromptTokens;
        const take = Math.min(remaining, prefillBudget);
        prefillPlan.set(req, take);
        prefillTokensPlanned += take;
        prefillBudget -= take;
      }

      const waitingSnapshot = [...this.waiting].sort((a, b) => a.arrivalMs - b.arrivalMs);
      for (const req of waitingSnapshot) {
        if (this.running.length >= cfg.maxNumSeqs) break;
        const cachedIds = this.previewPrefixIds(req);
        const cachedTokens = cachedIds.length * BLOCK_SIZE;
        const remaining = req.promptTokens - cachedTokens;
        if (remaining <= 0) {
          this.admitWaiting(req);
          scheduledDecodeList.push(req);
          continue;
        }
        if (prefillBudget <= 0) break;
        const take = Math.min(remaining, prefillBudget);
        if (!this.canAffordAdmissionFromPreview(cachedIds, cachedTokens + take)) {
          break;
        }
        this.admitWaiting(req);
        prefillPlan.set(req, take);
        prefillTokensPlanned += take;
        prefillBudget -= take;
      }
    } else {
      // Non-chunked prefill-priority scheduling: whole prompts are scheduled in FCFS order;
      // decodes only use token budget left over by prefills.
      const candidates = [...prefillRunning, ...this.waiting].sort((a, b) => a.arrivalMs - b.arrivalMs);
      let usedPrefillBudget = 0;
      for (const req of candidates) {
        const isWaiting = req.computedPromptTokens === 0 && !this.running.includes(req);
        if (isWaiting && this.running.length >= cfg.maxNumSeqs) break;

        const cachedIds = this.previewPrefixIds(req);
        const hitTokens = cachedIds.length * BLOCK_SIZE;
        const remaining = req.promptTokens - hitTokens;

        const fitsBudget =
          usedPrefillBudget + remaining <= budget ||
          (usedPrefillBudget === 0 && prefillPlan.size === 0);
        if (!fitsBudget) {
          if (isWaiting) break;
          continue;
        }
        if (isWaiting && !this.canAffordAdmissionFromPreview(cachedIds, req.promptTokens)) {
          break;
        }

        if (isWaiting) {
          this.admitWaiting(req);
        }

        if (remaining > 0) {
          prefillPlan.set(req, remaining);
          usedPrefillBudget += remaining;
        } else {
          scheduledDecodeList.push(req);
        }
        if (usedPrefillBudget >= budget) break;
      }

      const decodeBudget = Math.max(0, budget - usedPrefillBudget);
      const eligibleDecodes = decodeRunning.filter((r) => !scheduledDecodeList.includes(r));
      scheduledDecodeList.push(...eligibleDecodes.slice(0, decodeBudget));
    }

    for (const req of this.running) req.committedThisStep = false;

    // Compute prefill FLOPs before mutating computedPromptTokens.
    let prefillFlopsTotal = 0;
    let prefillTokensTotal = 0;
    const hw = cfg.hardware;
    const model = hw.model;
    const quant = hw.quant;
    const effFlops = getEffectivePrefillFlopsPerSec(model, hw.gpu, quant, hw, cfg.tp);
    const effBwBytesPerMs = (hw.gpu.bandwidthGBs * GB * hw.bwEfficiency) / 1000;

    // Allocate blocks in priority order; once allocated, a request's blocks are committed for this step.
    const survivingDecodes: SimRequest[] = [];
    for (const req of scheduledDecodeList) {
      if (!this.running.includes(req)) continue; // Preempted by an earlier allocation this step.
      const kvNow = req.computedPromptTokens + req.generatedTokens;
      if (this.allocateAdditionalBlocks(req, kvNow + 1)) {
        req.committedThisStep = true;
        survivingDecodes.push(req);
      } else {
        this.abortRequest(req);
      }
    }

    const survivingPrefills = new Map<SimRequest, number>();
    for (const [req, chunk] of prefillPlan) {
      if (!this.running.includes(req) || req.committedThisStep) continue;
      const computedAfter = req.computedPromptTokens + chunk;
      const finishes = computedAfter >= req.promptTokens;
      const targetKv = computedAfter + (finishes ? 1 : 0);
      if (this.allocateAdditionalBlocks(req, targetKv)) {
        req.committedThisStep = true;
        survivingPrefills.set(req, chunk);
        const ctxMid = req.computedPromptTokens + chunk * 0.5;
        prefillFlopsTotal +=
          chunk * (2 * model.activeParamsB * GB + 4 * model.layers * model.hiddenSize * Math.max(64, ctxMid));
        prefillTokensTotal += chunk;
      } else {
        this.abortRequest(req);
      }
    }

    const prefillComputeMs = prefillTokensTotal > 0 ? (prefillFlopsTotal / effFlops) * 1000 : 0;

    // Advance prompt computation for prefilled survivors.
    for (const [req, chunk] of survivingPrefills) {
      req.computedPromptTokens += chunk;
      req.lastPrefillTokens = chunk;
      req.blocksDirty = true;
      this.markComputedBlocksReady(req);
    }
    for (const req of this.running) {
      if (req.computedPromptTokens < req.promptTokens) req.lastPrefillTokens = 0;
    }

    const emitters: SimRequest[] = [...survivingDecodes];
    for (const req of survivingPrefills.keys()) {
      if (req.computedPromptTokens >= req.promptTokens && req.tokensGeneratedTotal < req.maxOutputTokens) {
        emitters.push(req);
      }
    }

    // Decode cost (includes emitters produced by prefill forward pass).
    let decodeWeightBytes = 0;
    let decodeKvBytes = 0;
    let decodeComputeMs = 0;
    if (emitters.length > 0) {
      decodeWeightBytes = getWeightsPerGpuBytes(model, quant, cfg.tp);
      if (model.isMoe) {
        const activeRatio = model.activeParamsB / model.paramsB;
        decodeWeightBytes *=
          activeRatio + (1 - activeRatio) * (1 - Math.exp(-emitters.length / 16));
      }
      const kvBytesPerGpuToken = getKvBytesPerGpuToken(model, hw.kvBytes, cfg.tp);
      for (const req of emitters) {
        const ctxRead = req.computedPromptTokens + req.generatedTokens + 1;
        decodeKvBytes += ctxRead * kvBytesPerGpuToken;
      }
      decodeComputeMs =
        ((emitters.length * 2 * model.activeParamsB * GB) / effFlops) * 1000;
    }
    const decodeMemMs = (decodeWeightBytes + decodeKvBytes) / effBwBytesPerMs;
    const decodeBodyMs = emitters.length > 0 ? Math.max(decodeMemMs, decodeComputeMs) : 0;
    const tpCommMs = this.estimateCommMs(emitters.length + prefillTokensTotal);
    const stepOverhead = prefillTokensTotal > 0 || emitters.length > 0 ? 1.4 : 0;

    // When non-chunked, prefill and decode execute as separate forward passes -> additive.
    // When chunked, they share a forward pass -> overlap most weight reads, keep additive KV + compute.
    const stepMs = cfg.enableChunkedPrefill
      ? prefillComputeMs + decodeBodyMs * 0.75 + tpCommMs + stepOverhead
      : prefillComputeMs + decodeBodyMs + tpCommMs + stepOverhead;

    const safeStepMs = Math.max(0.5, stepMs);
    const startMs = this.simTimeMs;
    this.simTimeMs += safeStepMs;

    // Emit tokens at end of iteration.
    const completedNow: SimRequest[] = [];
    for (const req of emitters) {
      req.generatedTokens += 1;
      req.tokensGeneratedTotal += 1;

      if (req.firstTokenMs === null) {
        req.firstTokenMs = this.simTimeMs;
        this.ttftRing.push(this.simTimeMs, req.firstTokenMs - req.arrivalMs);
      } else if (req.lastTokenMs !== null) {
        this.itlRing.push(this.simTimeMs, this.simTimeMs - req.lastTokenMs);
      }
      req.lastTokenMs = this.simTimeMs;
      this.tokenRing.push(this.simTimeMs, 1);

      if (
        req.tokensGeneratedTotal >= req.maxOutputTokens ||
        req.promptTokens + req.tokensGeneratedTotal >= hw.maxModelLen
      ) {
        completedNow.push(req);
      }
    }

    for (const req of completedNow) {
      this.releaseBlocks(req);
      this.removeFromRunning(req);
      this.completedCount += 1;
    }

    // Update block state colors when requests transition from prefill to decode.
    for (const req of this.running) {
      if (req.blocksDirty) {
        const state =
          req.computedPromptTokens < req.promptTokens
            ? BLOCK_PRIVATE_PREFILL
            : BLOCK_PRIVATE_DECODE;
        for (const b of req.blocks) {
          if (this.blockRefs[b] === 1) {
            this.blockStates[b] = this.blockIdToKey.has(b) ? BLOCK_PREFIX_SHARED : state;
          }
        }
        req.blocksDirty = false;
      }
    }

    if (this.running.length === 0 && prefillTokensTotal === 0 && emitters.length === 0) {
      // Pure idle step (should be rare due to idle fast-forward).
      const idleJump = Math.max(0, Math.min(targetIdleAdvance(startMs, cfg), safeStepMs));
      return Math.max(idleJump, 1);
    }
    return safeStepMs;
  }

  private estimateCommMs(batchTokens: number): number {
    const tp = this.cfg.tp;
    if (tp <= 1) return 0;
    const gpu = this.cfg.hardware.gpu;
    const model = this.cfg.hardware.model;
    const linkBytesPerSec = Math.max(1, gpu.interconnectGBs) * GB;
    const payload = Math.max(1, batchTokens) * model.hiddenSize * 2;
    const transferMs = (payload / linkBytesPerSec) * 1000 * 0.1;
    const latencyMs = Math.log2(tp) * model.layers * (gpu.nvlink ? 0.001 : 0.003);
    return transferMs + latencyMs;
  }

  private usedKvRatio(): number {
    if (this.totalBlocks === 0) return 0;
    const used = this.totalBlocks - this.freeStack.length - this.lruEvictable.size;
    return Math.max(0, Math.min(1, used / this.totalBlocks));
  }

  private computeWindowMetrics(atTime: number): {
    tps: number;
    tpot: number;
    ttft: number;
  } {
    const windowMs = Math.max(1000, Math.min(WINDOW_MS, atTime));
    const tokens = this.tokenRing.sum(atTime, windowMs);
    const tps = (tokens * 1000) / windowMs;
    const tpot = this.itlRing.mean(atTime, windowMs, 0);
    const [ttftP50] = this.ttftRing.percentiles(atTime, windowMs, [0.5], 0);
    return { tps, tpot, ttft: ttftP50 };
  }

  getSnapshot(): SimulatorSnapshot {
    let freeBlocks = 0;
    let evictableCachedBlocks = 0;
    let sharedActiveBlocks = 0;
    let privatePrefillBlocks = 0;
    let privateDecodeBlocks = 0;
    for (let i = 0; i < this.totalBlocks; i += 1) {
      switch (this.blockStates[i]) {
        case BLOCK_FREE:
          freeBlocks += 1;
          break;
        case BLOCK_CACHE_EVICTABLE:
          evictableCachedBlocks += 1;
          break;
        case BLOCK_PREFIX_SHARED:
          sharedActiveBlocks += 1;
          break;
        case BLOCK_PRIVATE_PREFILL:
          privatePrefillBlocks += 1;
          break;
        case BLOCK_PRIVATE_DECODE:
          privateDecodeBlocks += 1;
          break;
        default:
          break;
      }
    }

    const windowMs = Math.max(1000, Math.min(WINDOW_MS, this.simTimeMs));
    const tokens = this.tokenRing.sum(this.simTimeMs, windowMs);
    const tps = (tokens * 1000) / windowMs;
    const tpotMean = this.itlRing.mean(this.simTimeMs, windowMs, 0);
    const [, tpotP95] = this.itlRing.percentiles(this.simTimeMs, windowMs, [0.5, 0.95], 0);
    const [ttftP50, ttftP95] = this.ttftRing.percentiles(this.simTimeMs, windowMs, [0.5, 0.95], 0);

    const promptArrivedWindow = this.promptArrivalRing.sum(this.simTimeMs, windowMs);
    const cachedWindow = this.cachedArrivalRing.sum(this.simTimeMs, windowMs);
    const windowHitRate = promptArrivedWindow > 0 ? cachedWindow / promptArrivedWindow : 0;
    const cumulativeHitRate =
      this.cumulativePromptTokens > 0
        ? this.cumulativeCachedTokens / this.cumulativePromptTokens
        : 0;

    let prefillCount = 0;
    let decodeCount = 0;
    let queueWaitSum = 0;
    for (const r of this.running) {
      if (r.computedPromptTokens < r.promptTokens) prefillCount += 1;
      else decodeCount += 1;
    }
    for (const r of this.waiting) queueWaitSum += this.simTimeMs - r.arrivalMs;

    const activeSource = [...this.running, ...this.waiting].sort((a, b) => {
      const rank = (r: SimRequest) =>
        r.computedPromptTokens >= r.promptTokens
          ? 0
          : this.running.includes(r)
            ? 1
            : 2;
      return rank(a) - rank(b) || a.arrivalMs - b.arrivalMs;
    });

    const activeRequests: ActiveRequestView[] = activeSource.slice(0, 60).map((r) => ({
      id: r.id,
      state:
        !this.running.includes(r)
          ? 'waiting'
          : r.computedPromptTokens < r.promptTokens
            ? 'prefill'
            : 'decode',
      promptTokens: r.promptTokens,
      computedPromptTokens: r.computedPromptTokens,
      generatedTokens: r.tokensGeneratedTotal,
      maxOutputTokens: r.maxOutputTokens,
      cachedTokens: r.lastCachedTokens,
      blocksCount: r.blocks.length,
      waitMs: Math.max(0, this.simTimeMs - r.arrivalMs),
      ttftMs: r.firstTokenMs !== null ? r.firstTokenMs - r.arrivalMs : null,
      preemptions: r.preemptions,
    }));

    return {
      simTimeMs: this.simTimeMs,
      runningCount: this.running.length,
      prefillCount,
      decodeCount,
      waitingCount: this.waiting.length,
      completedCount: this.completedCount,
      abortedCount: this.abortedCount,
      preemptions: this.preemptions,
      droppedArrivals: this.droppedArrivals,
      totalBlocks: this.totalBlocks,
      freeBlocks,
      evictableCachedBlocks,
      sharedActiveBlocks,
      privatePrefillBlocks,
      privateDecodeBlocks,
      usedKvRatio: (this.totalBlocks - freeBlocks - evictableCachedBlocks) / this.totalBlocks,
      throughputTokensPerSec: tps,
      tpotMeanMs: tpotMean,
      tpotP95Ms: tpotP95,
      ttftP50Ms: ttftP50,
      ttftP95Ms: ttftP95,
      avgQueueWaitMs: this.waiting.length > 0 ? queueWaitSum / this.waiting.length : 0,
      windowPrefixHitRate: windowHitRate,
      cumulativePrefixHitRate: cumulativeHitRate,
      activeRequests,
      history: [...this.history],
      blockStates: this.blockStates,
    };
  }

  /** Test helper for block-pool conservation invariants. */
  verifyBlockInvariants(): { ok: boolean; message?: string } {
    const seenFree = new Set<number>();
    for (const b of this.freeStack) {
      if (b < 0 || b >= this.totalBlocks || seenFree.has(b)) {
        return { ok: false, message: `Duplicate or invalid free block ${b}` };
      }
      seenFree.add(b);
      if (this.blockStates[b] !== BLOCK_FREE || this.blockRefs[b] !== 0) {
        return { ok: false, message: `Free stack block ${b} not marked free` };
      }
    }
    for (let i = 0; i < this.totalBlocks; i += 1) {
      if (this.blockRefs[i] === 0 && this.blockStates[i] !== BLOCK_FREE && !this.lruEvictable.has(i)) {
        return { ok: false, message: `Unreferenced cached block ${i} missing from LRU` };
      }
      if (this.blockRefs[i] === 0 && this.lruEvictable.has(i) && this.blockStates[i] !== BLOCK_CACHE_EVICTABLE) {
        return { ok: false, message: `LRU block ${i} wrong state` };
      }
    }
    const allRequests = [...this.running, ...this.waiting];
    for (const r of allRequests) {
      const unique = new Set(r.blocks);
      if (unique.size !== r.blocks.length) {
        return { ok: false, message: `Request ${r.id} holds duplicate block refs` };
      }
      const isRunning = this.running.includes(r);
      const expected = isRunning
        ? Math.ceil((r.computedPromptTokens + r.generatedTokens) / BLOCK_SIZE)
        : 0;
      if (r.blocks.length !== expected) {
        return { ok: false, message: `Request ${r.id} holds ${r.blocks.length} blocks, expected ${expected}` };
      }
    }
    return { ok: true };
  }
}

function targetIdleAdvance(_startMs: number, _cfg: SimulatorConfig): number {
  return 10;
}
