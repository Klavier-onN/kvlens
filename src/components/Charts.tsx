import { useEffect, useRef, useState } from 'react';

export interface ChartSeries {
  label: string;
  colorVar: string;
  values: number[];
}

function niceCeiling(value: number): number {
  if (!Number.isFinite(value) || value <= 0) return 1;
  const exp = Math.floor(Math.log10(value));
  const base = 10 ** exp;
  const norm = value / base;
  const nice = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
  return nice * base;
}

function formatAxis(v: number): string {
  if (v >= 10000) return `${(v / 1000).toFixed(0)}k`;
  if (v >= 100) return v.toFixed(0);
  if (v >= 10) return v.toFixed(1).replace(/\.0$/, '');
  if (v === 0) return '0';
  return v.toFixed(1);
}

export function LineChart({
  title,
  series,
  xValues,
  yUnit = '',
  formatValue,
  height = 176,
  ariaLabel,
  emptyText = '',
  categoryAxis = false,
}: {
  title: string;
  series: ChartSeries[];
  xValues: number[];
  yUnit?: string;
  formatValue?: (v: number) => string;
  height?: number;
  ariaLabel: string;
  emptyText?: string;
  categoryAxis?: boolean;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(520);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const update = () => setWidth(Math.max(220, Math.floor(el.clientWidth)));
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const n = xValues.length;
  const fmt = formatValue ?? ((v: number) => formatAxis(v));
  const cleanSeries = series.map((s) => ({
    ...s,
    values: s.values.map((v) => (Number.isFinite(v) && v >= 0 ? v : 0)),
  }));

  const left = 52;
  const right = 14;
  const top = 12;
  const bottom = 26;
  const plotW = Math.max(20, width - left - right);
  const plotH = height - top - bottom;

  let rawMax = 1;
  for (const s of cleanSeries) {
    for (const v of s.values) if (v > rawMax) rawMax = v;
  }
  const maxY = niceCeiling(rawMax);

  const minX = n > 0 ? Math.min(...xValues) : 0;
  const maxX = n > 0 ? Math.max(...xValues) : 1;
  const spanX = Math.max(1e-6, maxX - minX);

  const xAt = (i: number) => {
    if (n <= 1) return left + plotW / 2;
    if (categoryAxis) return left + (i / (n - 1)) * plotW;
    return left + ((xValues[i] - minX) / spanX) * plotW;
  };
  const yAt = (v: number) => top + plotH - (Math.min(maxY, Math.max(0, v)) / maxY) * plotH;

  const gridTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => maxY * f);

  const xTickIndices: number[] = [];
  if (n > 0) {
    if (categoryAxis && n <= 8) {
      for (let i = 0; i < n; i += 1) xTickIndices.push(i);
    } else {
      const count = Math.min(5, n);
      for (let k = 0; k < count; k += 1) {
        const idx = count === 1 ? 0 : Math.round((k * (n - 1)) / (count - 1));
        if (!xTickIndices.includes(idx)) xTickIndices.push(idx);
      }
    }
  }

  const activeIdx =
    hoverIdx !== null && hoverIdx < n ? hoverIdx : n > 0 ? n - 1 : null;

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (n === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * width;
    if (categoryAxis) {
      const ratio = Math.max(0, Math.min(1, (relX - left) / plotW));
      setHoverIdx(Math.round(ratio * (n - 1)));
      return;
    }
    const targetX = minX + ((relX - left) / plotW) * spanX;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < n; i += 1) {
      const d = Math.abs(xValues[i] - targetX);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    setHoverIdx(best);
  };

  return (
    <figure className="chart-figure">
      <div className="chart-topline">
        <span className="chart-title">{title}</span>
        {activeIdx !== null ? (
          <span className="chart-readout num">
            {cleanSeries.map((s) => (
              <span key={s.label} className="chart-readout-item">
                <span
                  className="legend-swatch"
                  style={{ backgroundColor: s.colorVar }}
                  aria-hidden="true"
                />
                {fmt(s.values[activeIdx] ?? 0)}
                {yUnit ? ` ${yUnit}` : ''}
              </span>
            ))}
          </span>
        ) : null}
      </div>
      <div ref={wrapRef} className="chart-body">
        {n === 0 ? (
          <div className="chart-empty" style={{ minHeight: height }} role="status">
            {emptyText}
          </div>
        ) : (
          <svg
            width={width}
            height={height}
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label={ariaLabel}
            onPointerMove={handlePointerMove}
            onPointerLeave={() => setHoverIdx(null)}
          >
            {gridTicks.map((val, i) => {
              const y = yAt(val);
              return (
                <g key={i}>
                  <line
                    x1={left}
                    x2={left + plotW}
                    y1={y}
                    y2={y}
                    stroke="var(--color-rule)"
                    strokeWidth={1}
                  />
                  <text x={left - 8} y={y + 4} textAnchor="end" className="chart-tick num">
                    {formatAxis(val)}
                  </text>
                </g>
              );
            })}
            {xTickIndices.map((idx) => (
              <text
                key={idx}
                x={xAt(idx)}
                y={height - 6}
                textAnchor={idx === 0 ? 'start' : idx === n - 1 ? 'end' : 'middle'}
                className="chart-tick num"
              >
                {categoryAxis || Number.isInteger(xValues[idx])
                  ? String(xValues[idx])
                  : xValues[idx].toFixed(1)}
              </text>
            ))}
            {cleanSeries.map((s) =>
              s.values.length > 1 ? (
                <polyline
                  key={s.label}
                  fill="none"
                  stroke={s.colorVar}
                  strokeWidth={2}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  points={s.values.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ')}
                />
              ) : (
                <circle
                  key={s.label}
                  cx={xAt(0)}
                  cy={yAt(s.values[0] ?? 0)}
                  r={3}
                  fill={s.colorVar}
                />
              ),
            )}
            {hoverIdx !== null && hoverIdx < n ? (
              <g aria-hidden="true">
                <line
                  x1={xAt(hoverIdx)}
                  x2={xAt(hoverIdx)}
                  y1={top}
                  y2={top + plotH}
                  stroke="var(--color-muted)"
                  strokeWidth={1}
                />
                {cleanSeries.map((s) => (
                  <circle
                    key={s.label}
                    cx={xAt(hoverIdx)}
                    cy={yAt(s.values[hoverIdx] ?? 0)}
                    r={3.5}
                    fill={s.colorVar}
                  />
                ))}
              </g>
            ) : null}
          </svg>
        )}
      </div>
    </figure>
  );
}
