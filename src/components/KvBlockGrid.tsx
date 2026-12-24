import { useEffect, useMemo, useRef, useState } from 'react';
import {
  BLOCK_CACHE_EVICTABLE,
  BLOCK_FREE,
  BLOCK_PREFIX_SHARED,
  BLOCK_PRIVATE_DECODE,
  BLOCK_PRIVATE_PREFILL,
} from '../engine/simulator';
import { useI18n } from '../i18n';

interface Palette {
  free: string;
  cache: string;
  shared: string;
  prefill: string;
  decode: string;
}

function readPalette(): Palette {
  const cs = getComputedStyle(document.documentElement);
  const get = (name: string) => cs.getPropertyValue(name).trim();
  return {
    free: get('--color-block-free'),
    cache: get('--color-block-cache'),
    shared: get('--color-block-shared'),
    prefill: get('--color-block-prefill'),
    decode: get('--color-block-decode'),
  };
}

export function KvBlockCanvas({
  blockStates,
  totalBlocks,
}: {
  blockStates: Uint8Array;
  totalBlocks: number;
}) {
  const { t } = useI18n();
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const paletteRef = useRef<Palette | null>(null);
  const [width, setWidth] = useState(640);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const update = () => setWidth(Math.max(240, Math.floor(el.clientWidth)));
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    paletteRef.current = readPalette();
  }, []);

  const cols = width < 480 ? 36 : 56;
  const maxRows = 16;
  const capacityBins = cols * maxRows;
  const binsCount = Math.max(1, Math.min(totalBlocks, capacityBins));
  const blocksPerBin = totalBlocks / binsCount;

  // Address interleaving: spread physically contiguous allocations evenly across
  // the canvas via a coprime multiplicative stride (bijective block mapping).
  const stride = useMemo(() => {
    const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
    let candidate = 6151;
    while (totalBlocks > 1 && gcd(candidate, totalBlocks) !== 1) candidate += 2;
    return candidate;
  }, [totalBlocks]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || totalBlocks <= 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    const cssWidth = width;
    const cssHeight = cssHeightBase(width);
    if (canvas.width !== Math.round(cssWidth * dpr) || canvas.height !== Math.round(cssHeight * dpr)) {
      canvas.width = Math.round(cssWidth * dpr);
      canvas.height = Math.round(cssHeight * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    const pal = paletteRef.current ?? readPalette();
    paletteRef.current = pal;

    const gap = cssWidth < 480 ? 2 : 3;
    const cellW = (cssWidth - gap * (cols - 1)) / cols;
    const rows = Math.min(maxRows, Math.ceil(binsCount / cols));
    const cellH = Math.min(12, (cssHeight - gap * (rows - 1)) / rows);
    const gridH = rows * cellH + (rows - 1) * gap;
    const offsetY = Math.max(0, (cssHeight - gridH) / 2);

    const binStats = new Uint32Array(binsCount * 5);
    for (let i = 0; i < totalBlocks && i < blockStates.length; i += 1) {
      const pos = Number((BigInt(i) * BigInt(stride)) % BigInt(totalBlocks));
      const bin = Math.min(binsCount - 1, Math.floor((pos * binsCount) / totalBlocks));
      const st = blockStates[i];
      if (st >= 0 && st <= 4) binStats[bin * 5 + st] += 1;
    }

    const stateColors: Record<number, string> = {
      [BLOCK_CACHE_EVICTABLE]: pal.cache,
      [BLOCK_PREFIX_SHARED]: pal.shared,
      [BLOCK_PRIVATE_PREFILL]: pal.prefill,
      [BLOCK_PRIVATE_DECODE]: pal.decode,
    };

    const drawRect = (x: number, y: number, w: number, h: number, r: number) => {
      if (w <= 0 || h <= 0) return;
      ctx.beginPath();
      if (typeof ctx.roundRect === 'function') {
        ctx.roundRect(x, y, w, h, Math.min(r, w / 2, h / 2));
      } else {
        ctx.rect(x, y, w, h);
      }
      ctx.fill();
    };

    for (let b = 0; b < binsCount; b += 1) {
      const base = b * 5;
      const nonFree =
        binStats[base + 1] + binStats[base + 2] + binStats[base + 3] + binStats[base + 4];
      let dominant = BLOCK_FREE;
      let best = 0;
      for (let st = 1; st <= 4; st += 1) {
        const c = binStats[base + st];
        if (c > best) {
          best = c;
          dominant = st;
        }
      }

      const col = b % cols;
      const row = Math.floor(b / cols);
      if (row >= rows) break;
      const x = col * (cellW + gap);
      const y = offsetY + row * (cellH + gap);
      const radius = Math.min(2.5, cellW * 0.28);

      ctx.fillStyle = pal.free;
      drawRect(x, y, cellW, cellH, radius);

      if (nonFree > 0) {
        const ratio = Math.min(1, nonFree / Math.max(1, blocksPerBin));
        ctx.fillStyle = stateColors[dominant] ?? pal.decode;
        if (ratio >= 0.98) {
          drawRect(x, y, cellW, cellH, radius);
        } else {
          const innerH = Math.max(2.5, cellH * ratio);
          drawRect(x, y + (cellH - innerH), cellW, innerH, radius * 0.8);
        }
      }
    }
  });

  const legend = useMemo(
    () => [
      { label: t('sim.legend.free'), colorVar: 'var(--color-block-free)' },
      { label: t('sim.legend.cache'), colorVar: 'var(--color-block-cache)' },
      { label: t('sim.legend.shared'), colorVar: 'var(--color-block-shared)' },
      { label: t('sim.legend.prefill'), colorVar: 'var(--color-block-prefill)' },
      { label: t('sim.legend.decode'), colorVar: 'var(--color-block-decode)' },
    ],
    [t],
  );

  return (
    <div className="kv-canvas-block">
      <div ref={wrapRef} className="kv-canvas-wrap">
        <canvas
          ref={canvasRef}
          className="kv-canvas"
          style={{ height: cssHeightBase(width) }}
          role="img"
          aria-label={t('sim.lensTitle')}
        />
      </div>
      <ul className="kv-legend" aria-label={t('sim.lensTitle')}>
        {legend.map((item) => (
          <li key={item.label} className="kv-legend-item">
            <span
              className="legend-swatch"
              style={{ backgroundColor: item.colorVar }}
              aria-hidden="true"
            />
            <span>{item.label}</span>
          </li>
        ))}
      </ul>
      <div className="kv-caption-row">
        <span>{t('sim.blockSizeNote', { n: Math.max(1, Math.round(blocksPerBin)) })}</span>
        <span className="caption-secondary">{t('sim.blocksCaption')}</span>
      </div>
    </div>
  );
}

function cssHeightBase(width: number): number {
  return width < 480 ? 168 : 204;
}
