// Small SVG charts in the site's own type and colours (no chart library): the dashboard's score gauge, window
// and segment bars, and the research page's comparison charts. Every chart scales to its box (viewBox, width 100%).
import type React from 'react';

export const COLOR = {
  fake: '#E07F70',
  real: '#7FBF8E',
  served: '#CCD0CF',
  series2: '#9BA8AB',
  series3: '#4A5C6A',
  series4: '#253745',
  ink: '#CCD0CF',
  muted: '#9BA8AB',
  grid: 'rgba(204,208,207,0.10)',
  axis: 'rgba(204,208,207,0.26)',
};

const W = 640;
const font = { fontFamily: 'var(--font-text)' };
const mono = { fontFamily: 'var(--font-mono)' };

function Frame({ title, height, children, label }: { title: string; height: number; children: React.ReactNode; label: string }) {
  return (
    <figure className="chart">
      <figcaption className="chart__title">{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label} style={font}>{children}</svg>
    </figure>
  );
}

function ThresholdLine({ y, x0, x1 }: { y: number; x0: number; x1: number }) {
  return (
    <g>
      <line x1={x0} x2={x1} y1={y} y2={y} stroke={COLOR.ink} strokeWidth="1.5" strokeDasharray="4 4" />
      <text x={x1} y={y - 6} textAnchor="end" fontSize="12" fill={COLOR.muted}>threshold</text>
    </g>
  );
}

/** Vertical bars on a 0..1 scale with an optional threshold line (window scores, segment scores, mean heat). */
export function BarChart({ title, label, bars, threshold, yLabel, xLabel, max = 1, height = 300, valueDigits = 2, showValues = true }: {
  title: string;
  label: string;
  bars: { key: string; x: string; value: number | null; color: string; hover: string; note?: string }[];
  threshold?: number;
  yLabel: string;
  xLabel: string;
  max?: number;
  height?: number;
  valueDigits?: number;
  showValues?: boolean;
}) {
  const left = 48, right = 12, top = 24, bottom = 52;
  const ph = height - top - bottom, pw = W - left - right;
  const y = (v: number) => top + ph - (Math.min(v, max) / max) * ph;
  const slot = pw / Math.max(1, bars.length), bw = Math.max(3, Math.min(56, slot * 0.68));
  const labelEvery = Math.ceil(bars.length / 12);
  return (
    <Frame title={title} height={height} label={label}>
      {[0, 0.5, 1].map(t => (
        <g key={t}>
          <line x1={left} x2={W - right} y1={y(t * max)} y2={y(t * max)} stroke={COLOR.grid} />
          <text x={left - 8} y={y(t * max) + 4} textAnchor="end" fontSize="11" fill={COLOR.muted} style={mono}>{(t * max).toFixed(max === 1 ? 1 : 2)}</text>
        </g>
      ))}
      {bars.map((b, i) => {
        const cx = left + slot * i + slot / 2;
        const v = b.value ?? 0.03 * max;
        return (
          <g key={b.key}>
            <rect x={cx - bw / 2} y={y(v)} width={bw} height={top + ph - y(v)} rx="3" fill={b.value == null ? COLOR.series4 : b.color}>
              <title>{b.hover}</title>
            </rect>
            {showValues && bars.length <= 16 && (
              <text x={cx} y={y(v) - 6} textAnchor="middle" fontSize="11" fill={COLOR.ink} style={mono}>
                {b.value == null ? '–' : b.value.toFixed(valueDigits)}
              </text>
            )}
            {i % labelEvery === 0 && <text x={cx} y={top + ph + 16} textAnchor="middle" fontSize="11" fill={COLOR.muted}>{b.x}</text>}
            {b.note && <text x={cx} y={top + ph + 30} textAnchor="middle" fontSize="11" fill={COLOR.muted}>{b.note}</text>}
          </g>
        );
      })}
      {threshold != null && <ThresholdLine y={y(threshold)} x0={left} x1={W - right} />}
      <line x1={left} x2={W - right} y1={top + ph} y2={top + ph} stroke={COLOR.axis} />
      <text x={left + pw / 2} y={height - 6} textAnchor="middle" fontSize="12" fill={COLOR.muted}>{xLabel}</text>
      <text transform={`translate(14 ${top + ph / 2}) rotate(-90)`} textAnchor="middle" fontSize="12" fill={COLOR.muted}>{yLabel}</text>
    </Frame>
  );
}

/** The half-circle gauge: the score on 0..max, the threshold as a tick, the bar in the verdict's colour. */
export function Gauge({ title, value, threshold, max = 1, color, format, ticks }: {
  title: string;
  value: number;
  threshold: number;
  max?: number;
  color: string;
  format: (v: number) => string;
  ticks: number[];
}) {
  const cx = 160, cy = 160, r = 120, sw = 26;
  const pt = (v: number, rr: number) => {
    const a = Math.PI * (1 - Math.min(Math.max(v / max, 0), 1));
    return [cx + rr * Math.cos(a), cy - rr * Math.sin(a)];
  };
  const arc = (from: number, to: number) => {
    const [x0, y0] = pt(from, r), [x1, y1] = pt(to, r);
    return `M${x0} ${y0} A${r} ${r} 0 0 1 ${x1} ${y1}`;
  };
  const [tx0, ty0] = pt(threshold, r - sw / 2 - 6), [tx1, ty1] = pt(threshold, r + sw / 2 + 6);
  return (
    <figure className="chart chart--gauge">
      <figcaption className="chart__title">{title}</figcaption>
      <svg viewBox="0 0 320 200" role="img" aria-label={`${title}: ${format(value)}, threshold ${format(threshold)}`} style={font}>
        <path d={arc(0, threshold)} stroke="rgba(204,208,207,0.10)" strokeWidth={sw} fill="none" />
        <path d={arc(threshold, max)} stroke="rgba(204,208,207,0.20)" strokeWidth={sw} fill="none" />
        {value > 0 && <path d={arc(0, value)} stroke={color} strokeWidth={sw * 0.55} fill="none" strokeLinecap="butt" />}
        <line x1={tx0} y1={ty0} x2={tx1} y2={ty1} stroke={COLOR.ink} strokeWidth="3" />
        {ticks.map(t => {
          const [x, y] = pt(t, r + sw / 2 + 16);
          return <text key={t} x={x} y={y + 4} textAnchor="middle" fontSize="11" fill={COLOR.muted} style={mono}>{t}</text>;
        })}
        <text x={cx} y={cy - 8} textAnchor="middle" fontSize="40" fontWeight="500" fill={COLOR.ink} style={mono}>{format(value)}</text>
        <text x={cx} y={cy + 22} textAnchor="middle" fontSize="12" fill={COLOR.muted}>threshold {format(threshold)}</text>
      </svg>
    </figure>
  );
}

export type Series = { name: string; color: string; colors?: string[]; values: (number | null)[]; errLo?: (number | null)[]; errHi?: (number | null)[] };

function Legend({ series }: { series: { name: string; color: string }[] }) {
  return (
    <ul className="chart__legend">
      {series.map(s => <li key={s.name}><i style={{ background: s.color }} />{s.name}</li>)}
    </ul>
  );
}

/** Grouped vertical bars with error bars (AUC per test set and model). */
export function GroupedBars({ title, label, groups, series, yMin, yMax, yLabel, height = 340 }: {
  title: string; label: string; groups: string[]; series: Series[]; yMin: number; yMax: number; yLabel: string; height?: number;
}) {
  const left = 52, right = 8, top = 16, bottom = 36;
  const ph = height - top - bottom, pw = W - left - right;
  const y = (v: number) => top + ph - ((v - yMin) / (yMax - yMin)) * ph;
  const gw = pw / groups.length, inner = gw * 0.82, bw = inner / series.length;
  const ticks = [yMin, (yMin + yMax) / 2, yMax];
  return (
    <figure className="chart">
      <figcaption className="chart__title">{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label} style={font}>
        {ticks.map(t => (
          <g key={t}>
            <line x1={left} x2={W - right} y1={y(t)} y2={y(t)} stroke={COLOR.grid} />
            <text x={left - 8} y={y(t) + 4} textAnchor="end" fontSize="11" fill={COLOR.muted} style={mono}>{t.toFixed(2)}</text>
          </g>
        ))}
        {groups.map((g, gi) => (
          <g key={g}>
            {series.map((s, si) => {
              const v = s.values[gi];
              if (v == null) return null;
              const x = left + gw * gi + (gw - inner) / 2 + bw * si;
              const lo = s.errLo?.[gi], hi = s.errHi?.[gi];
              return (
                <g key={s.name}>
                  <rect x={x + 1} y={y(v)} width={bw - 2} height={top + ph - y(v)} rx="2" fill={s.color}><title>{`${s.name}\n${g}: AUC ${v.toFixed(3)}`}</title></rect>
                  {lo != null && hi != null && (
                    <g stroke={COLOR.muted} strokeWidth="1.2">
                      <line x1={x + bw / 2} x2={x + bw / 2} y1={y(lo)} y2={y(hi)} />
                      <line x1={x + bw / 2 - 3} x2={x + bw / 2 + 3} y1={y(lo)} y2={y(lo)} />
                      <line x1={x + bw / 2 - 3} x2={x + bw / 2 + 3} y1={y(hi)} y2={y(hi)} />
                    </g>
                  )}
                </g>
              );
            })}
            <text x={left + gw * gi + gw / 2} y={top + ph + 18} textAnchor="middle" fontSize="12" fill={COLOR.muted}>{g}</text>
          </g>
        ))}
        <line x1={left} x2={W - right} y1={top + ph} y2={top + ph} stroke={COLOR.axis} />
        <text transform={`translate(14 ${top + ph / 2}) rotate(-90)`} textAnchor="middle" fontSize="12" fill={COLOR.muted}>{yLabel}</text>
      </svg>
      <Legend series={series} />
    </figure>
  );
}

/** Horizontal bars, one or more series per row, with optional error bars (ablation, per-method AUC). */
export function HBars({ title, label, rows, series, xMin, xMax, xLabel, rowHeight = 44 }: {
  title: string; label: string; rows: string[]; series: Series[]; xMin: number; xMax: number; xLabel: string; rowHeight?: number;
}) {
  const left = 196, right = 16, top = 8, bottom = 40;
  const height = top + bottom + rows.length * rowHeight;
  const pw = W - left - right;
  const x = (v: number) => left + ((Math.min(Math.max(v, xMin), xMax) - xMin) / (xMax - xMin)) * pw;
  const inner = rowHeight * 0.72, bh = inner / series.length;
  const ticks = [xMin, (xMin + xMax) / 2, xMax];
  return (
    <figure className="chart">
      <figcaption className="chart__title">{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label} style={font}>
        {ticks.map(t => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top} y2={top + rows.length * rowHeight} stroke={COLOR.grid} />
            <text x={x(t)} y={top + rows.length * rowHeight + 16} textAnchor="middle" fontSize="11" fill={COLOR.muted} style={mono}>{t.toFixed(2)}</text>
          </g>
        ))}
        {rows.map((r, ri) => (
          <g key={r}>
            <text x={left - 10} y={top + rowHeight * ri + rowHeight / 2 + 4} textAnchor="end" fontSize="12" fill={COLOR.ink}>{r}</text>
            {series.map((s, si) => {
              const v = s.values[ri];
              if (v == null) return null;
              const yy = top + rowHeight * ri + (rowHeight - inner) / 2 + bh * si;
              const err = s.errHi?.[ri];
              return (
                <g key={s.name}>
                  <rect x={left} y={yy + 1} width={x(v) - left} height={bh - 2} rx="2" fill={s.colors?.[ri] ?? s.color}><title>{`${s.name}\n${r}: AUC ${v.toFixed(3)}`}</title></rect>
                  <text x={x(v) - 6} y={yy + bh / 2 + 4} textAnchor="end" fontSize="11" fill={[COLOR.served, COLOR.series2].includes(s.colors?.[ri] ?? s.color) ? '#06141B' : COLOR.ink} style={mono}>{v.toFixed(3)}</text>
                  {err != null && err > 0 && (
                    <g stroke={COLOR.ink} strokeWidth="1.2">
                      <line x1={x(v - err)} x2={x(v + err)} y1={yy + bh / 2} y2={yy + bh / 2} />
                      <line x1={x(v + err)} x2={x(v + err)} y1={yy + bh / 2 - 4} y2={yy + bh / 2 + 4} />
                    </g>
                  )}
                </g>
              );
            })}
          </g>
        ))}
        <text x={left + pw / 2} y={height - 4} textAnchor="middle" fontSize="12" fill={COLOR.muted}>{xLabel}</text>
      </svg>
      {series.length > 1 && <Legend series={series} />}
    </figure>
  );
}

/** Lines with markers over categories (robustness to degradations). */
export function LineChart({ title, label, categories, series, yMin, yMax, yLabel, height = 340 }: {
  title: string; label: string; categories: string[]; series: Series[]; yMin: number; yMax: number; yLabel: string; height?: number;
}) {
  const left = 52, right = 24, top = 16, bottom = 36;
  const ph = height - top - bottom, pw = W - left - right;
  const y = (v: number) => top + ph - ((v - yMin) / (yMax - yMin)) * ph;
  const x = (i: number) => left + (pw / (categories.length - 1)) * i;
  const ticks = [yMin, (yMin + yMax) / 2, yMax];
  return (
    <figure className="chart">
      <figcaption className="chart__title">{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label} style={font}>
        {ticks.map(t => (
          <g key={t}>
            <line x1={left} x2={W - right} y1={y(t)} y2={y(t)} stroke={COLOR.grid} />
            <text x={left - 8} y={y(t) + 4} textAnchor="end" fontSize="11" fill={COLOR.muted} style={mono}>{t.toFixed(2)}</text>
          </g>
        ))}
        {categories.map((c, i) => <text key={c} x={x(i)} y={top + ph + 18} textAnchor="middle" fontSize="12" fill={COLOR.muted}>{c}</text>)}
        {series.map(s => {
          const pts = s.values.map((v, i) => (v == null ? null : [x(i), y(v)] as const)).filter(Boolean) as (readonly [number, number])[];
          return (
            <g key={s.name}>
              <polyline points={pts.map(p => p.join(',')).join(' ')} fill="none" stroke={s.color} strokeWidth="2.5" />
              {s.values.map((v, i) => v == null ? null : (
                <circle key={i} cx={x(i)} cy={y(v)} r="5" fill={s.color} stroke="#06141B" strokeWidth="2"><title>{`${s.name}\n${categories[i]}: AUC ${v.toFixed(3)}`}</title></circle>
              ))}
            </g>
          );
        })}
        <line x1={left} x2={W - right} y1={top + ph} y2={top + ph} stroke={COLOR.axis} />
        <text transform={`translate(14 ${top + ph / 2}) rotate(-90)`} textAnchor="middle" fontSize="12" fill={COLOR.muted}>{yLabel}</text>
      </svg>
      <Legend series={series} />
    </figure>
  );
}
