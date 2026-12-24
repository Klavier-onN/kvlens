import { useId, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { useI18n } from '../i18n';

export function SegmentedControl<T extends string | number>({
  label,
  ariaLabel,
  value,
  options,
  onChange,
}: {
  label?: string;
  ariaLabel?: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (value: T) => void;
}) {
  return (
    <div className="seg-field">
      {label ? <span className="field-label">{label}</span> : null}
      <div className="seg" role="group" aria-label={ariaLabel ?? label}>
        {options.map((option) => (
          <button
            key={String(option.value)}
            type="button"
            className={`seg-item${option.value === value ? ' is-active' : ''}`}
            aria-pressed={option.value === value}
            onClick={() => onChange(option.value)}
          >
            {option.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export function SliderField({
  label,
  value,
  min,
  max,
  step = 1,
  unit,
  hint,
  formatValue,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  unit?: string;
  hint?: string;
  formatValue?: (v: number) => string;
  onChange: (value: number) => void;
}) {
  const id = useId();
  const display = formatValue ? formatValue(value) : String(value);
  return (
    <div className="field">
      <div className="field-head">
        <label htmlFor={id}>{label}</label>
        <output htmlFor={id} className="field-value num">
          {display}
          {unit ? ` ${unit}` : ''}
        </output>
      </div>
      <input
        id={id}
        name={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <p className="field-hint">{hint ?? ''}</p>
    </div>
  );
}

export function SelectField({
  label,
  value,
  options,
  hint,
  onChange,
}: {
  label: string;
  value: string | number;
  options: { value: string | number; label: string }[];
  hint?: string;
  onChange: (value: string) => void;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} name={id} value={String(value)} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => (
          <option key={String(o.value)} value={String(o.value)}>
            {o.label}
          </option>
        ))}
      </select>
      <p className="field-hint">{hint ?? ''}</p>
    </div>
  );
}

export function TextInputField({
  label,
  value,
  type = 'text',
  min,
  max,
  step,
  placeholder,
  hint,
  inputMode,
  onChange,
}: {
  label: string;
  value: string | number;
  type?: 'text' | 'number' | 'url';
  min?: number;
  max?: number;
  step?: number;
  placeholder?: string;
  hint?: string;
  inputMode?: 'text' | 'numeric' | 'decimal' | 'url';
  onChange: (value: string) => void;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <input
        id={id}
        name={id}
        type={type}
        autoComplete="off"
        inputMode={inputMode ?? (type === 'number' ? 'decimal' : undefined)}
        min={min}
        max={max}
        step={step}
        value={value}
        placeholder={placeholder}
        onChange={(e) => onChange(e.target.value)}
      />
      <p className="field-hint">{hint ?? ''}</p>
    </div>
  );
}

export function ToggleRow({
  label,
  hint,
  checked,
  onChange,
}: {
  label: string;
  hint?: string;
  checked: boolean;
  onChange: (next: boolean) => void;
}) {
  const id = useId();
  return (
    <div className="toggle-row">
      <div className="toggle-copy" onClick={() => onChange(!checked)}>
        <span className="toggle-title" id={id}>
          {label}
        </span>
        {hint ? <span className="toggle-hint">{hint}</span> : null}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-labelledby={id}
        className={`switch-btn${checked ? ' is-on' : ''}`}
        onClick={() => onChange(!checked)}
      >
        <span className="switch-track" aria-hidden="true">
          <span className="switch-thumb" />
        </span>
      </button>
    </div>
  );
}

export function CopyButton({ text, label }: { text: string; label?: string }) {
  const { t } = useI18n();
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);

  const handleCopy = async () => {
    let ok = false;
    try {
      await navigator.clipboard.writeText(text);
      ok = true;
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try {
        ok = document.execCommand('copy');
      } catch {
        ok = false;
      }
      document.body.removeChild(ta);
    }
    if (ok) {
      setCopied(true);
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      timerRef.current = window.setTimeout(() => setCopied(false), 1600);
    }
  };

  return (
    <button type="button" className="btn" onClick={handleCopy}>
      {copied ? t('common.copied') : (label ?? t('common.copy'))}
    </button>
  );
}

export type BadgeTone = 'neutral' | 'accent' | 'ok' | 'warn' | 'error' | 'cache';

export function Badge({ tone = 'neutral', children }: { tone?: BadgeTone; children: ReactNode }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

export function ProgressBar({ ratio, tone = 'accent' }: { ratio: number; tone?: 'accent' | 'cache' }) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(ratio) ? ratio : 0));
  return (
    <div className={`progress-track progress-${tone}`} aria-hidden="true">
      <div className="progress-fill" style={{ transform: `scaleX(${clamped})` }} />
    </div>
  );
}
