import { BriefPanel } from '../components/BriefPanel'
import { select } from 'd3-selection'
import 'd3-transition'
import { zoom, zoomIdentity } from 'd3-zoom'
import type { ZoomBehavior, ZoomTransform } from 'd3-zoom'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { AtlasPoint, ChallengeResult, ClusterCard, ClusterDetail } from '../api'
import { api, fmt } from '../api'
import { Contributions } from '../components/Evidence'
import { OutcomeTag } from '../components/Mark'
import { SpecThumb } from '../components/Spectrogram'
import { audio, useAudio } from '../lib/audio'
import { navigate } from '../lib/router'

const COLORS: Record<string, string> = {
  known: '#A7D9AD',
  unfamiliar: '#9EC9DC',
  ambiguous: '#F3F4EC',
  noise: '#7d8c85',
  reference: '#4d5c55',
}

type View = 'map' | 'list'

export function Atlas({ clusterParam, focusParam }: { clusterParam: number | null; focusParam: string | null }) {
  const [data, setData] = useState<{ points: AtlasPoint[]; clusters: ClusterCard[]; space: string; note: string } | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [cid, setCid] = useState<number | null>(clusterParam)
  const [detail, setDetail] = useState<ClusterDetail | null>(null)
  const [show, setShow] = useState<Record<string, boolean>>({ known: true, unfamiliar: true, ambiguous: true, noise: true, reference: true })
  const [view, setView] = useState<View>('map')
  const [hover, setHover] = useState<AtlasPoint | null>(null)
  const svgRef = useRef<SVGSVGElement>(null)
  const zoomRef = useRef<ZoomBehavior<SVGSVGElement, unknown> | null>(null)
  const [tf, setTf] = useState<ZoomTransform>(zoomIdentity)
  const [size, setSize] = useState({ w: 900, h: 640 })

  useEffect(() => { api.atlas().then(setData).catch((e) => setErr(e.message)) }, [])
  useEffect(() => {
    if (cid === null) { setDetail(null); return }
    api.cluster(cid).then(setDetail).catch((e) => setErr(e.message))
  }, [cid])

  useEffect(() => {
    const el = svgRef.current
    if (!el) return
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    const z = zoom<SVGSVGElement, unknown>().scaleExtent([0.8, 14]).on('zoom', (ev) => setTf(ev.transform))
    zoomRef.current = z
    select(el).call(z)
    return () => { ro.disconnect(); select(el).on('.zoom', null) }
  }, [data, view])

  const pad = 36
  const sx = (x: number) => pad + x * (size.w - 2 * pad)
  const sy = (y: number) => pad + (1 - y) * (size.h - 2 * pad)
  const focus = data?.points.find((p) => p.event_id === focusParam) ?? null
  const members = useMemo(() => new Set(detail?.members.map((m) => m.row) ?? []), [detail])

  // centre on the cluster / focused event on arrival
  useEffect(() => {
    if (!data || !svgRef.current || !zoomRef.current) return
    const pts = focus ? [focus] : data.points.filter((p) => cid !== null && p.cluster === cid)
    if (!pts.length) return
    const cx = pts.reduce((s, p) => s + sx(p.x), 0) / pts.length
    const cy = pts.reduce((s, p) => s + sy(p.y), 0) / pts.length
    const k = 2.2
    const t = zoomIdentity.translate(size.w / 2 - k * cx, size.h / 2 - k * cy).scale(k)
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const sel = select(svgRef.current)
    if (reduce) sel.call(zoomRef.current.transform, t)
    else sel.transition().duration(560).call(zoomRef.current.transform as never, t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, cid, focusParam, size.w, size.h])

  const zoomBy = (k: number) => { if (svgRef.current && zoomRef.current) select(svgRef.current).transition().duration(240).call(zoomRef.current.scaleBy as never, k) }
  const reset = () => { if (svgRef.current && zoomRef.current) select(svgRef.current).transition().duration(300).call(zoomRef.current.transform as never, zoomIdentity) }

  const pick = (c: number | null) => {
    setCid(c)
    navigate(c === null ? '/atlas' : `/atlas?c=${c}${focusParam ? `&focus=${encodeURIComponent(focusParam)}` : ''}`, { replace: true })
  }

  if (err) return <main className="page"><p role="alert">Could not load the atlas: {err}</p></main>
  const visible = data?.points.filter((p) => show[p.outcome]) ?? []
  const clusterSorted = [...(data?.clusters ?? [])].sort((a, b) => (b.top_priority ?? b.mean_priority) - (a.top_priority ?? a.mean_priority))
  const labelled = new Set(clusterSorted.slice(0, 10).map((c) => c.cluster_id))

  return (
    <main className="page" id="main">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'end', gap: 16, marginBottom: 18, flexWrap: 'wrap' }}>
        <div>
          <span className="eyebrow">Discovery atlas</span>
          <h1 className="h-section" style={{ marginTop: 6 }}>Unfamiliar patterns, by sound similarity</h1>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }} role="group" aria-label="Show outcomes">
          {(['unfamiliar', 'ambiguous', 'known', 'noise', 'reference'] as const).map((o) => (
            <button key={o} className="chip" aria-pressed={show[o]} onClick={() => setShow((s) => ({ ...s, [o]: !s[o] }))}>
              <span aria-hidden="true" className="dot" style={{ background: COLORS[o] }} />{o === 'reference' ? 'Library' : o[0].toUpperCase() + o.slice(1)}
            </button>
          ))}
          <span style={{ width: 8 }} />
          <div className="ab" role="group" aria-label="View">
            <button aria-pressed={view === 'map'} onClick={() => setView('map')}>Map</button>
            <button aria-pressed={view === 'list'} onClick={() => setView('list')}>List</button>
          </div>
        </div>
      </div>
      <div className="atlas">
        <div>
          {view === 'map' ? (
            <div className="atlas-canvas">
              <svg ref={svgRef} role="img" aria-label={`Similarity map of ${visible.length} events. Use the list view for an accessible table.`}>
                <g transform={tf.toString()}>
                  {visible.map((p) => {
                    const isMember = members.has(p.row)
                    const isFocus = focus?.row === p.row
                    const r = (p.outcome === 'reference' ? 1.6 : 2.6) / Math.sqrt(tf.k) * (isMember ? 1.5 : 1)
                    return (
                      <circle
                        key={p.row}
                        cx={sx(p.x)}
                        cy={sy(p.y)}
                        r={isFocus ? 6 / Math.sqrt(tf.k) : r}
                        fill={isFocus ? '#F4BB72' : COLORS[p.outcome]}
                        opacity={detail && !isMember && !isFocus ? 0.22 : p.outcome === 'reference' ? 0.6 : 0.9}
                        stroke={isMember ? '#F3F4EC' : 'none'}
                        strokeWidth={0.8 / tf.k}
                        onPointerEnter={() => setHover(p)}
                        onPointerLeave={() => setHover(null)}
                        onClick={() => p.cluster !== null ? pick(p.cluster) : navigate(`/observation/${p.media_id}?e=${encodeURIComponent(p.event_id)}`, { transition: true })}
                        style={{ cursor: 'pointer' }}
                      />
                    )
                  })}
                  {focus && <circle cx={sx(focus.x)} cy={sy(focus.y)} r={14 / Math.sqrt(tf.k)} fill="none" stroke="#F4BB72" strokeWidth={1.2 / tf.k} />}
                  {data?.clusters.map((c) => {
                    if (!labelled.has(c.cluster_id) && cid !== c.cluster_id && tf.k < 2.5) return null
                    const pts = data.points.filter((p) => p.cluster === c.cluster_id)
                    if (!pts.length) return null
                    const x = pts.reduce((s, p) => s + sx(p.x), 0) / pts.length
                    const y = Math.min(...pts.map((p) => sy(p.y)))
                    return (
                      <text key={c.cluster_id} x={x} y={y - 8 / tf.k} textAnchor="middle" fontSize={11 / tf.k} fill={cid === c.cluster_id ? '#F4BB72' : '#ABBAB2'} style={{ fontFamily: 'var(--mono)', cursor: 'pointer' }} onClick={() => pick(c.cluster_id)}>
                        P{c.cluster_id}
                      </text>
                    )
                  })}
                </g>
              </svg>
              <div className="atlas-note">{data?.note} Space: {data?.space}.</div>
              <div className="atlas-zoom">
                <button className="icon-btn ghost" aria-label="Zoom in" onClick={() => zoomBy(1.5)}>+</button>
                <button className="icon-btn ghost" aria-label="Zoom out" onClick={() => zoomBy(1 / 1.5)}>−</button>
                <button className="icon-btn ghost" aria-label="Reset view" onClick={reset}>⤢</button>
              </div>
              <div className="atlas-legend" aria-hidden="true">
                <span><span style={{ color: COLORS.unfamiliar }}>●</span> unfamiliar</span>
                <span><span style={{ color: COLORS.ambiguous }}>●</span> ambiguous</span>
                <span><span style={{ color: COLORS.known }}>●</span> known</span>
                <span><span style={{ color: COLORS.noise }}>●</span> noise</span>
                <span><span style={{ color: COLORS.reference }}>●</span> library</span>
                <span><span style={{ color: '#F4BB72' }}>●</span> selected</span>
              </div>
              {hover && (
                <div style={{ position: 'absolute', right: 14, bottom: 14, padding: '8px 12px', borderRadius: 12, background: 'rgba(20,28,25,0.92)', border: '1px solid var(--line)', fontSize: 13, maxWidth: 320 }}>
                  <OutcomeTag outcome={hover.outcome} />
                  <div style={{ marginTop: 6 }}>{hover.outcome === 'reference' || hover.outcome === 'known' ? (hover.common_name || hover.species) : `Nearest library: ${hover.common_name || hover.species}`}</div>
                  <div className="meta mono">{hover.media_id} · {hover.date} · {hover.recordist}{hover.cluster !== null ? ` · P${hover.cluster}` : ''}</div>
                </div>
              )}
            </div>
          ) : (
            <div className="panel" style={{ maxHeight: 'calc(100vh - 210px)', overflow: 'auto', padding: 8 }}>
              <table className="listview">
                <thead><tr><th>Event</th><th>Outcome</th><th>Nearest / library species</th><th>Pattern</th><th>Recordist</th><th>Date</th></tr></thead>
                <tbody>
                  {visible.filter((p) => p.outcome !== 'reference').sort((a, b) => b.priority - a.priority).slice(0, 400).map((p) => (
                    <tr key={p.row} tabIndex={0} onClick={() => navigate(`/observation/${p.media_id}?e=${encodeURIComponent(p.event_id)}`, { transition: true })} onKeyDown={(e) => { if (e.key === 'Enter') navigate(`/observation/${p.media_id}?e=${encodeURIComponent(p.event_id)}`) }}>
                      <td className="mono">{p.event_id}</td><td><OutcomeTag outcome={p.outcome} /></td><td>{p.common_name || p.species}</td><td className="mono">{p.cluster !== null ? `P${p.cluster}` : '—'}</td><td className="mono">{p.recordist}</td><td className="mono">{p.date}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="side">
          {detail ? <ClusterPanel d={detail} onClose={() => pick(null)} /> : (
            <div className="panel" style={{ padding: 18 }}>
              <h2 className="h-card">Recurring unfamiliar patterns</h2>
              <p className="meta" style={{ margin: '6px 0 12px' }}>HDBSCAN groups of unfamiliar calls in the representation chosen on the calibration split, ordered by mean review priority. Outliers stay unclustered and visible in the queue.</p>
              <ul className="cluster-list">
                {clusterSorted.map((c) => (
                  <li key={c.cluster_id}>
                    <button aria-pressed={cid === c.cluster_id} onClick={() => pick(c.cluster_id)}>
                      <span>
                        <span className="mono" style={{ color: 'var(--amber)' }}>P{c.cluster_id}</span>{' '}
                        <span style={{ fontWeight: 600 }}>{c.n_recordings} recording{c.n_recordings === 1 ? '' : 's'} · {c.n_recordists} recordist{c.n_recordists === 1 ? '' : 's'}</span>
                        <div className="meta">{c.closest ? <>closest library call {c.closest.common_name || c.closest.species} <span className="mono">{c.closest.similarity.toFixed(2)}</span> · </> : null}{c.n_events} events</div>
                      </span>
                      <span className="mono faint">{fmt(c.top_priority ?? c.mean_priority)}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
    </main>
  )
}

function ClusterPanel({ d, onClose }: { d: ClusterDetail; onClose: () => void }) {
  const a = useAudio()
  const [excl, setExcl] = useState<string[]>([])
  const [collapse, setCollapse] = useState(false)
  const [mute, setMute] = useState<string[]>([])
  const [res, setRes] = useState<ChallengeResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { setExcl([]); setCollapse(false); setMute([]); setRes(null) }, [d.cluster_id])

  const run = async () => {
    setBusy(true); setErr(null)
    try { setRes(await api.challenge(d.cluster_id, { exclude_recordists: excl, collapse_repeats: collapse, mute_sources: mute })) }
    catch (e) { setErr((e as Error).message) }
    finally { setBusy(false) }
  }
  const resetAll = () => { setExcl([]); setCollapse(false); setMute([]); setRes(null) }
  const outRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    // bring the before/after into view when the server answers
    if (!res || !outRef.current) return
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    outRef.current.scrollIntoView({ block: 'nearest', behavior: reduce ? 'auto' : 'smooth' })
  }, [res])
  const nothing = !excl.length && !collapse && !mute.length

  return (
    <>
      <div className="panel enter" style={{ padding: 18, display: 'flex', flexDirection: 'column', gap: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'start', gap: 12 }}>
          <div>
            <span className="eyebrow">Pattern P{d.cluster_id}</span>
            <h2 className="h-card" style={{ fontSize: 20, marginTop: 4 }}>{d.n_recordings} recordings · {d.n_recordists} independent recordist{d.n_recordists === 1 ? '' : 's'}</h2>
            <div className="meta">{d.n_events} events · {d.n_sites} site cell{d.n_sites === 1 ? '' : 's'} · {d.date_range[0]} → {d.date_range[1]}</div>
          </div>
          <button className="btn small" onClick={onClose}>Close</button>
        </div>
        <div className="strip">
          {d.representatives.map((r) => {
            const key = `clu:${r.event_id}`
            const playing = a.key === key && a.playing
            return (
              <button key={r.event_id} className="clip" style={{ padding: 0, textAlign: 'left', cursor: 'pointer' }} onClick={() => playing ? audio.pause() : void audio.play(`/media/audio/${r.media_id}`, key, r.t0, r.t1)} aria-label={`${playing ? 'Pause' : 'Play'} representative clip from ${r.recordist}`}>
                <SpecThumb spec={r.spectrogram} t0={r.t0} t1={r.t1} height={72} />
                <div className="cap"><span>{playing ? '❚❚' : '▶'} {r.recordist}</span><span className="mono">{r.date}</span></div>
              </button>
            )
          })}
        </div>
        <dl className="kv">
          <dt>Closest library call</dt><dd style={{ fontFamily: 'var(--sans)' }}>{d.closest ? `${d.closest.common_name || d.closest.species} · similarity ${d.closest.similarity.toFixed(2)}` : '—'}</dd>
          <dt>Members' nearest library species</dt><dd style={{ fontFamily: 'var(--sans)' }}>{d.nearest_library_species.map((s) => `${s.common_name || s.species} ×${s.n}`).join(', ')}</dd>
          <dt>Cohesion (events)</dt><dd>{fmt(d.cohesion)}</dd>
          <dt>Cohesion (background control)</dt><dd>{fmt(d.background_cohesion)}</dd>
          <dt>Dominant recordist share</dt><dd>{fmt(d.dominant_recordist_share)}</dd>
          <dt>Source labels (evaluation only)</dt><dd style={{ fontFamily: 'var(--sans)' }}>{d.source_labels.map((s) => `${s.common_name || s.species} ×${s.n}`).join(', ')}</dd>
        </dl>
        {d.quality_concerns.length > 0 && <ul style={{ margin: 0, paddingLeft: 18 }}>{d.quality_concerns.map((q) => <li key={q} className="issue">{q}</li>)}</ul>}
        <p className="meta">Background control: if quiet windows from the same recordings are as alike as the calls, recording conditions rather than biology may drive the group.</p>
        <button className="btn small" style={{ alignSelf: 'start' }} onClick={() => navigate(`/observation/${d.medoid_media}?e=${encodeURIComponent(d.medoid_event)}`, { transition: true })}>Inspect representative call</button>
      </div>

      <section className="challenge" aria-label="Challenge this finding">
        <div>
          <span className="eyebrow" style={{ color: 'var(--amber)' }}>Challenge this finding</span>
          <h3 className="h-card" style={{ marginTop: 4 }}>Would this alert survive a second look?</h3>
          <p className="meta" style={{ margin: '4px 0 0' }}>Remove part of the evidence and Canopy re-clusters and re-ranks on the server. The stored study is never changed.</p>
        </div>
        <div className="opts">
          {d.challenge_options.recordists.length > 0 && (
            <fieldset style={{ border: 0, padding: 0, margin: 0 }}>
              <legend className="meta" style={{ marginBottom: 6 }}>Exclude a recordist</legend>
              {d.challenge_options.recordists.slice(0, 6).map((r) => (
                <label key={r.id} className="check">
                  <input type="checkbox" checked={excl.includes(r.id)} onChange={(e) => setExcl((x) => e.target.checked ? [...x, r.id] : x.filter((y) => y !== r.id))} />
                  <span><span className="mono">{r.label}</span> <span className="faint">· {r.events} event{r.events === 1 ? '' : 's'}</span></span>
                </label>
              ))}
            </fieldset>
          )}
          {d.challenge_options.collapse_repeats && (
            <label className="check"><input type="checkbox" checked={collapse} onChange={(e) => setCollapse(e.target.checked)} /><span>Collapse repeated clips from the same observation</span></label>
          )}
          {d.challenge_options.mute_sources.includes('geo') && (
            <label className="check"><input type="checkbox" checked={mute.includes('geo')} onChange={(e) => setMute(e.target.checked ? ['geo'] : [])} /><span>Mute geomodel corroboration</span></label>
          )}
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button className="btn amber" onClick={run} disabled={busy || nothing}>{busy ? 'Recomputing…' : 'Recompute'}</button>
          <button className="btn small" onClick={resetAll} disabled={!res && nothing}>Restore original</button>
        </div>
        {err && <p role="alert" style={{ color: 'var(--error)' }}>{err}</p>}
        {res && <div ref={outRef} aria-live="polite"><ChallengeOut r={res} /></div>}
      </section>
      <BriefPanel cid={d.cluster_id} />
    </>
  )
}

function ChallengeOut({ r }: { r: ChallengeResult }) {
  const label = { persists: 'Stable', persists_weaker: 'Persists, weaker', persists_single_source: 'Survives on one source', dissolves: 'Dissolves' }[r.status]
  const good = r.status === 'persists' || r.status === 'persists_weaker'
  return (
    <div className="enter" style={{ display: 'flex', flexDirection: 'column', gap: 12 }} aria-live="polite">
      <span className={`status-pill ${good ? 'status-persists' : 'status-dissolves'}`}>{label}</span>
      <div className="ba">
        <div><div className="meta">Before</div><div className="v">{r.before.n_recordists} recordists</div><div className="meta mono">{r.before.n_events} events · pattern priority {fmt(r.before.priority, 3)} · rank {r.before.rank_among_clusters}/{r.before.n_clusters}</div></div>
        <div><div className="meta">After</div><div className="v">{r.after ? `${r.after.n_recordists} recordists` : '—'}</div><div className="meta mono">{r.after ? `${r.after.n_events} events · pattern priority ${fmt(r.after.priority, 3)} · rank ${r.after.rank_among_clusters ?? '—'}/${r.after.n_clusters}` : 'no group survives'}</div></div>
      </div>
      <p style={{ margin: 0 }}>{r.why}</p>
      {r.after && <Contributions contrib={r.after.contrib} priority={r.after.priority} />}
      <p className="meta" style={{ margin: 0 }}>{r.note} Server recompute {r.latency_ms} ms.</p>
    </div>
  )
}
