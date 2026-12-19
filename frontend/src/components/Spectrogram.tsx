import { useCallback, useMemo, useRef } from 'react'
import type { Outcome, SpectrogramMeta } from '../api'
import { fmtHz, fmtTime } from '../api'

const fmtBand = (lo: number, hi: number) =>
  lo >= 1000 && hi >= 1000 ? `${(lo / 1000).toFixed(1)}–${(hi / 1000).toFixed(1)} kHz` : `${fmtHz(lo)}–${fmtHz(hi)}`

export interface SpecEvent {
  event_id: string
  t0: number
  t1: number
  f_low: number | null
  f_high: number | null
  outcome: Outcome
  label: string
}

const mel = (f: number) => 2595 * Math.log10(1 + f / 700)

export function freqToFrac(hz: number, spec: SpectrogramMeta) {
  return (mel(hz) - mel(spec.fmin_hz)) / (mel(spec.fmax_hz) - mel(spec.fmin_hz))
}

interface Props {
  spec: SpectrogramMeta
  events: SpecEvent[]
  selectedId: string | null
  onSelect: (e: SpecEvent) => void
  playhead: number | null
  onSeek: (t: number) => void
  height?: number
  label: string
  showAxes?: boolean
}

/**
 * The signature surface: the real log-mel spectrogram with highlighted calls.
 * A thin listening cursor travels through it during playback; clicking a call selects its exact
 * time and frequency bounds. Events are keyboard-focusable; arrow keys step between calls.
 */
export function Spectrogram({ spec, events, selectedId, onSelect, playhead, onSeek, height = 300, label, showAxes = true }: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const dur = spec.width / spec.px_per_s
  const x = (t: number) => `${(100 * t) / dur}%`
  const y = (hz: number) => `${100 * (1 - freqToFrac(hz, spec))}%`
  const sel = events.find((e) => e.event_id === selectedId) ?? null

  const xTicks = useMemo(() => {
    const step = dur > 20 ? 5 : dur > 8 ? 2 : 1
    const out: number[] = []
    for (let t = 0; t <= dur + 1e-6; t += step) out.push(t)
    return out
  }, [dur])

  const seekFromPointer = useCallback(
    (clientX: number) => {
      const r = ref.current?.getBoundingClientRect()
      if (!r) return
      const t = Math.max(0, Math.min(dur, ((clientX - r.left) / r.width) * dur))
      onSeek(t)
    },
    [dur, onSeek],
  )

  const onKey = (ev: React.KeyboardEvent) => {
    if (!events.length) return
    const i = Math.max(0, events.findIndex((e) => e.event_id === selectedId))
    if (ev.key === 'ArrowRight') { ev.preventDefault(); onSelect(events[Math.min(events.length - 1, i + 1)]) }
    if (ev.key === 'ArrowLeft') { ev.preventDefault(); onSelect(events[Math.max(0, i - 1)]) }
  }

  return (
    <div>
      <div className="spec-wrap" style={{ ['--spec-h' as string]: `${height}px` }}>
        {showAxes && (
          <div className="y-axis" aria-hidden="true" style={{ height }}>
            {spec.ticks.filter((t) => t.hz >= spec.fmin_hz && t.hz <= spec.fmax_hz).map((t) => (
              <span key={t.hz} style={{ top: `${100 * (1 - freqToFrac(t.hz, spec))}%` }}>{t.hz >= 1000 ? `${t.hz / 1000}k` : t.hz}</span>
            ))}
          </div>
        )}
        <div
          className="spec"
          ref={ref}
          role="group"
          aria-label={`${label}. Log-mel spectrogram, ${dur.toFixed(1)} seconds, ${fmtHz(spec.fmin_hz)} to ${fmtHz(spec.fmax_hz)}. ${events.length} detected event${events.length === 1 ? '' : 's'}. Use left and right arrow keys to move between events.`}
          tabIndex={0}
          onKeyDown={onKey}
          onPointerDown={(e) => {
            if ((e.target as Element).closest('[data-ev]')) return
            seekFromPointer(e.clientX)
          }}
        >
          <img src={spec.url} alt="" draggable={false} />
          <div className="vignette" />
          <svg aria-hidden="false">
            {sel && (
              <>
                <rect className="sel-shade" x="0" y="0" width={x(sel.t0)} height="100%" />
                <rect className="sel-shade" x={x(sel.t1)} y="0" width={`${100 - (100 * sel.t1) / dur}%`} height="100%" />
              </>
            )}
            {events.map((e) => {
              const fh = e.f_high ?? spec.fmax_hz
              const fl = e.f_low ?? spec.fmin_hz
              const top = 100 * (1 - freqToFrac(Math.min(fh * 1.08, spec.fmax_hz), spec))
              const bot = 100 * (1 - freqToFrac(Math.max(fl / 1.08, spec.fmin_hz), spec))
              const selected = e.event_id === selectedId
              return (
                <g key={e.event_id} data-ev>
                  <rect
                    className={`ev-box ${e.outcome}${selected ? ' selected' : ''}`}
                    x={x(e.t0)}
                    y={`${top}%`}
                    width={`${(100 * Math.max(0.05, e.t1 - e.t0)) / dur}%`}
                    height={`${Math.max(4, bot - top)}%`}
                    rx="4"
                    tabIndex={0}
                    role="button"
                    aria-pressed={selected}
                    aria-label={`${e.label}, ${e.t0.toFixed(2)} to ${e.t1.toFixed(2)} seconds, ${fmtHz(e.f_low)} to ${fmtHz(e.f_high)}`}
                    onClick={(ev) => { ev.stopPropagation(); onSelect(e) }}
                    onKeyDown={(ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); onSelect(e) } }}
                  />
                </g>
              )
            })}
            {sel && (
              <>
                {(sel.t1 - sel.t0) / dur > 0.22 ? (
                  <>
                    <text className="bound-label" x={x(sel.t0)} y="14" dx="4">{sel.t0.toFixed(2)} s</text>
                    <text className="bound-label" x={x(sel.t1)} y="14" dx="-4" textAnchor="end">{sel.t1.toFixed(2)} s</text>
                  </>
                ) : sel.t0 / dur < 0.7 ? (
                  <text className="bound-label" x={x(sel.t0)} y="14" dx="4">{sel.t0.toFixed(2)}–{sel.t1.toFixed(2)} s</text>
                ) : (
                  <text className="bound-label" x={x(sel.t1)} y="14" dx="-4" textAnchor="end">{sel.t0.toFixed(2)}–{sel.t1.toFixed(2)} s</text>
                )}
                {sel.f_high != null && sel.f_low != null && (() => {
                  // one band label; above the box, or below it when the box reaches the time labels
                  const hiF = Math.min(sel.f_high * 1.08, spec.fmax_hz)
                  const nearTop = (1 - freqToFrac(hiF, spec)) * height < 30
                  const loF = Math.max(sel.f_low / 1.08, spec.fmin_hz)
                  return nearTop
                    ? <text className="bound-label" x={x(sel.t0)} y={y(loF)} dx="4" dy="12">{fmtBand(sel.f_low, sel.f_high)}</text>
                    : <text className="bound-label" x={x(sel.t0)} y={y(hiF)} dx="4" dy="-4">{fmtBand(sel.f_low, sel.f_high)}</text>
                })()}
              </>
            )}
            {playhead !== null && playhead <= dur && (
              <>
                <line className="cursor-glow" x1={x(playhead)} x2={x(playhead)} y1="0" y2="100%" />
                <line className="cursor-line" x1={x(playhead)} x2={x(playhead)} y1="0" y2="100%" />
              </>
            )}
          </svg>
        </div>
      </div>
      {showAxes && (
        <div className="x-axis" aria-hidden="true">
          {xTicks.map((t) => (
            <span key={t} style={{ left: `${(100 * t) / dur}%` }}>{fmtTime(t).replace(/\.00$/, '')}</span>
          ))}
        </div>
      )}
    </div>
  )
}

/** Compact, non-interactive spectrogram crop centred on an event (references, cluster strips). */
export function SpecThumb({ spec, t0, t1, height = 72, pad = 1.0 }: { spec: SpectrogramMeta; t0: number; t1: number; height?: number; pad?: number }) {
  const dur = spec.width / spec.px_per_s
  const a = Math.max(0, t0 - pad)
  const b = Math.min(dur, t1 + pad)
  const span = Math.max(0.5, b - a)
  const widthPct = (100 * dur) / span
  const leftPct = (-100 * a) / span
  return (
    <div className="thumb" style={{ height }}>
      <img src={spec.url} alt="" style={{ width: `${widthPct}%`, left: `${leftPct}%` }} />
      <svg style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }} aria-hidden="true">
        <rect x={`${(100 * (t0 - a)) / span}%`} width={`${(100 * (t1 - t0)) / span}%`} y="0" height="100%" fill="none" stroke="rgba(244,187,114,0.8)" strokeWidth="1" rx="3" />
      </svg>
    </div>
  )
}
