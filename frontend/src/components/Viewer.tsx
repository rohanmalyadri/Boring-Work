import { useEffect, useMemo, useState } from 'react'
import type { EventDetail, Observation, Reference } from '../api'
import { fmt, fmtHz, fmtTime } from '../api'
import { audio, useAudio } from '../lib/audio'
import { OutcomeTag } from './Mark'
import { SpecThumb, Spectrogram } from './Spectrogram'
import type { SpecEvent } from './Spectrogram'

interface Props {
  obs: Observation
  selected: EventDetail | null
  onSelect: (e: EventDetail) => void
  height?: number
  headline?: React.ReactNode
  showReason?: boolean
  actions?: React.ReactNode
}

export function eventLabel(e: EventDetail) {
  if (e.outcome === 'known') return e.common_name || e.species_pred
  if (e.outcome === 'unfamiliar') return e.cluster !== null && (e.cluster_recordists ?? 0) > 1 ? `Recurring unfamiliar call · P${e.cluster}` : 'Unfamiliar call'
  if (e.outcome === 'noise') return 'Environmental noise'
  return 'Undecided — needs a listen'
}

export function Viewer({ obs, selected, onSelect, height = 300, headline, actions, showReason = true }: Props) {
  const a = useAudio()
  const key = `obs:${obs.media.media_id}`
  const src = obs.media.audio_url
  const ref: Reference | undefined = selected?.nearest_references?.[0]
  const refKey = ref ? `ref:${ref.event_id}` : ''
  const [ab, setAb] = useState<'A' | 'B'>('A')
  const isA = a.src === src && a.key === key
  const isB = !!ref && a.src === ref.audio_url && a.key === refKey
  const playhead = isA ? a.time : null
  const dur = obs.spectrogram.width / obs.spectrogram.px_per_s

  useEffect(() => { setAb('A') }, [selected?.event_id])

  const specEvents: SpecEvent[] = useMemo(
    () => obs.events.map((e) => ({ event_id: e.event_id, t0: e.t0, t1: e.t1, f_low: e.f_low, f_high: e.f_high, outcome: e.outcome, label: eventLabel(e) })),
    [obs],
  )

  const playSelection = () => {
    if (!selected) return
    setAb('A')
    void audio.play(src, key, selected.t0, selected.t1)
  }
  const playRef = () => {
    if (!ref) return
    setAb('B')
    void audio.play(ref.audio_url, refKey, ref.t0, ref.t1)
  }

  return (
    <div className="viewer">
      <div className="viewer-top">
        <div className="viewer-title">
          {headline ?? (
            <>
              <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                {selected && <OutcomeTag outcome={selected.outcome} />}
                <span className="meta mono">{obs.media.media_id} · {obs.media.date ?? 'date unknown'} · {obs.media.site_id}</span>
              </div>
              {selected && (
                <div className="name">
                  {eventLabel(selected)}
                  {selected.outcome === 'known' && <span className="sci">{selected.species_pred}</span>}
                </div>
              )}
            </>
          )}
        </div>
        {actions}
      </div>
      {showReason && selected?.explanation && <p className="reason" style={{ margin: '0 18px 6px' }}>{selected.explanation.reason}</p>}
      <Spectrogram
        spec={obs.spectrogram}
        events={specEvents}
        selectedId={selected?.event_id ?? null}
        onSelect={(e) => {
          const ev = obs.events.find((x) => x.event_id === e.event_id)
          if (ev) {
            onSelect(ev)
            audio.seek(src, key, ev.t0)
          }
        }}
        playhead={playhead}
        onSeek={(t) => audio.seek(src, key, t)}
        height={height}
        label={`Observation ${obs.media.media_id}`}
      />
      <ActivityTrack obs={obs} dur={dur} />
      {obs.events.length > 1 && (
        <div className="event-strip" role="group" aria-label="Events in this recording">
          {obs.events.map((e) => (
            <button key={e.event_id} className="event-chip" aria-pressed={e.event_id === selected?.event_id} onClick={() => { onSelect(e); audio.seek(src, key, e.t0) }}>
              <span className="mono">{e.t0.toFixed(1)}–{e.t1.toFixed(1)} s</span>
              <span>{eventLabel(e)}</span>
            </button>
          ))}
        </div>
      )}
      <div className="transport" role="group" aria-label="Playback">
        <button
          className="icon-btn"
          aria-label={isA && a.playing ? 'Pause' : 'Play recording'}
          onClick={() => { setAb('A'); audio.toggle(src, key) }}
        >
          {isA && a.playing ? (
            <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><rect x="2" y="1.5" width="3.4" height="11" rx="1" fill="currentColor" /><rect x="8.6" y="1.5" width="3.4" height="11" rx="1" fill="currentColor" /></svg>
          ) : (
            <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M3 1.8v10.4c0 .6.7 1 1.2.6l8-5.2c.5-.3.5-1 0-1.3l-8-5.1C3.7.9 3 1.2 3 1.8z" fill="currentColor" /></svg>
          )}
        </button>
        <span className="time">{fmtTime(isA ? a.time : 0)} / {fmtTime(dur)}</span>
        <input
          className="scrub"
          type="range"
          min={0}
          max={dur}
          step={0.01}
          value={isA ? Math.min(a.time, dur) : 0}
          aria-label="Playback position in seconds"
          aria-valuetext={`${(isA ? a.time : 0).toFixed(2)} seconds`}
          onChange={(e) => audio.seek(src, key, Number(e.target.value))}
        />
        <button className="btn small" onClick={playSelection} disabled={!selected}>Replay selection</button>
        {ref && (
          <div className="ab" role="group" aria-label="Compare with nearest reference">
            <button aria-pressed={ab === 'A' && isA} onClick={playSelection}>A · this</button>
            <button aria-pressed={ab === 'B' && isB} onClick={playRef}>B · reference</button>
          </div>
        )}
      </div>
      {ref && ab === 'B' && (
        <div style={{ margin: '0 18px 18px' }} className="enter">
          <div className="ref-card">
            <div>
              <div style={{ fontWeight: 600 }}>{ref.common_name || ref.species} <span className="muted" style={{ fontStyle: 'italic', fontWeight: 400 }}>{ref.species}</span></div>
              <div className="meta">Nearest library reference · cosine similarity {fmt(ref.similarity)} · {fmtHz(ref.f_low)}–{fmtHz(ref.f_high)} · recordist {ref.recordist}</div>
            </div>
            <span className="mono muted">{ref.t0.toFixed(2)}–{ref.t1.toFixed(2)} s</span>
            <div className="ref-thumb">
              <SpecThumb spec={ref.spectrogram} t0={ref.t0} t1={ref.t1} height={64} />
              {isB && (
                <svg style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }} aria-hidden="true">
                  {(() => {
                    const pad = 1.0
                    const d = ref.spectrogram.width / ref.spectrogram.px_per_s
                    const a0 = Math.max(0, ref.t0 - pad)
                    const b0 = Math.min(d, ref.t1 + pad)
                    const xx = (100 * (a.time - a0)) / Math.max(0.5, b0 - a0)
                    return <line x1={`${xx}%`} x2={`${xx}%`} y1="0" y2="100%" stroke="#F4BB72" strokeWidth="1.5" />
                  })()}
                </svg>
              )}
            </div>
            <div className="meta" style={{ gridColumn: '1 / -1' }}>{ref.attribution} · {ref.license}</div>
          </div>
        </div>
      )}
    </div>
  )
}

function ActivityTrack({ obs, dur }: { obs: Observation; dur: number }) {
  // Per-window biological activity (BirdNET, library-agnostic) drawn under the spectrogram.
  return (
    <div style={{ margin: '0 18px 8px 56px' }} className="activity-wrap">
      <svg className="activity" viewBox={`0 0 ${dur} 1`} preserveAspectRatio="none" role="img" aria-label="Biological activity per 3-second window">
        {obs.activity.map((w, i) => (
          <rect key={i} x={w.t0 + 0.9} width={1.2} y={1 - Math.max(0.06, w.bio)} height={Math.max(0.06, w.bio)} rx={0.3} fill={w.bio > 0.1 ? 'rgba(167,217,173,0.38)' : 'rgba(171,186,178,0.12)'} />
        ))}
      </svg>
    </div>
  )
}
