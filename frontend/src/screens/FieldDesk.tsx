import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { EventDetail, EventSummary, Observation, Study } from '../api'
import { api, fmt } from '../api'
import { Evidence } from '../components/Evidence'
import { OutcomeTag } from '../components/Mark'
import { Viewer, eventLabel } from '../components/Viewer'
import { navigate } from '../lib/router'

const FILTERS: [string, string][] = [
  ['', 'All'],
  ['import', 'My imports'],
  ['unfamiliar', 'Unfamiliar'],
  ['ambiguous', 'Ambiguous'],
  ['known', 'Known'],
  ['noise', 'Noise'],
]

export function queueTitle(i: EventSummary) {
  if (i.outcome === 'known') return i.common_name || i.species_pred
  if (i.outcome === 'unfamiliar') {
    if (i.cluster !== null && (i.cluster_recordists ?? 0) > 1) return `Recurring unfamiliar call · P${i.cluster}`
    return 'Unfamiliar call'
  }
  if (i.outcome === 'noise') return 'Environmental noise'
  return 'Undecided — needs a listen'
}

function queueDetail(i: EventSummary) {
  if (i.outcome === 'unfamiliar' && i.cluster !== null && (i.cluster_recordists ?? 0) > 1)
    return `${i.cluster_recordings} recordings · ${i.cluster_recordists} recordists${i.nearest ? ` · closest library call ${i.nearest.common_name || i.nearest.species} ${i.nearest.similarity.toFixed(2)}` : ''}`
  if ((i.outcome === 'unfamiliar' || i.outcome === 'ambiguous') && i.nearest)
    return `nearest library call: ${i.nearest.common_name || i.nearest.species} · similarity ${i.nearest.similarity.toFixed(2)}`
  return i.explanation?.reason ?? ''
}

export function FieldDesk({ study, mode, obsId, eventId, onImport }: { study: Study | null; mode: 'desk' | 'inspect'; obsId: string | null; eventId: string | null; onImport: () => void }) {
  const params = new URLSearchParams(location.search)
  const [filter, setFilter] = useState<string>(params.get('f') ?? sessionStorage.getItem('canopy.filter') ?? '')
  const [items, setItems] = useState<EventSummary[] | null>(null)
  const [total, setTotal] = useState(0)
  const [qcounts, setQcounts] = useState<Record<string, number>>({})
  const [obs, setObs] = useState<Observation | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const listRef = useRef<HTMLUListElement>(null)

  const loadQueue = useCallback(() => {
    const src = filter === 'import' ? 'import' : ''
    api.queue(filter === 'import' ? '' : filter, 150, src).then((q) => { setItems(q.items); setTotal(q.total); if (q.counts) setQcounts(q.counts) }).catch((e) => setErr(e.message))
  }, [filter])
  useEffect(() => { loadQueue(); sessionStorage.setItem('canopy.filter', filter) }, [loadQueue, filter])

  // which observation is in the viewer: explicit URL > remembered > top of queue
  const activeObs = obsId ?? items?.[0]?.media_id ?? null
  const activeEvent = eventId ?? (obsId ? null : items?.[0]?.event_id ?? null)

  useEffect(() => {
    if (!activeObs) return
    let live = true
    api.observation(activeObs).then((o) => { if (live) setObs(o) }).catch((e) => setErr(e.message))
    return () => { live = false }
  }, [activeObs])

  const selected: EventDetail | null = useMemo(() => {
    if (!obs) return null
    return obs.events.find((e) => e.event_id === activeEvent) ?? [...obs.events].sort((a, b) => b.priority - a.priority)[0] ?? null
  }, [obs, activeEvent])

  useEffect(() => {
    if (selected) sessionStorage.setItem('canopy.selection', JSON.stringify({ obs: selected.media_id, e: selected.event_id }))
  }, [selected])

  const select = (mediaId: string, ev: string, inspect = mode === 'inspect') => {
    const q = new URLSearchParams()
    if (filter) q.set('f', filter)
    q.set('e', ev)
    if (inspect) navigate(`/observation/${mediaId}?${q}`, { transition: true })
    else { q.set('obs', mediaId); navigate(`/?${q}`, { replace: true }) }
  }

  const onKeyList = (e: React.KeyboardEvent) => {
    if (!items?.length) return
    const i = items.findIndex((x) => x.event_id === selected?.event_id)
    if (e.key === 'ArrowDown' || e.key === 'j') { e.preventDefault(); const n = items[Math.min(items.length - 1, i + 1)]; select(n.media_id, n.event_id, false) }
    if (e.key === 'ArrowUp' || e.key === 'k') { e.preventDefault(); const n = items[Math.max(0, i - 1)]; select(n.media_id, n.event_id, false) }
    if (e.key === 'Enter' && selected) { e.preventDefault(); select(selected.media_id, selected.event_id, true) }
  }

  useEffect(() => {
    // keep the selected item visible inside the queue's own scroller; never scroll the page
    const list = listRef.current
    const el = list?.querySelector<HTMLElement>('[aria-selected="true"]')
    if (!list || !el || list.scrollHeight <= list.clientHeight) return
    const top = el.offsetTop - list.offsetTop
    if (top < list.scrollTop) list.scrollTop = top
    else if (top + el.offsetHeight > list.scrollTop + list.clientHeight) list.scrollTop = top + el.offsetHeight - list.clientHeight
  }, [selected?.event_id])

  if (err && !items) return <div className="page"><p role="alert">Could not load the study: {err}</p></div>
  if (items && items.length === 0 && !filter) return <EmptyDesk onImport={onImport} />

  const top = items?.[0]
  const counts = qcounts

  if (mode === 'inspect' && obs && selected) {
    const idx = items?.findIndex((x) => x.media_id === obs.media.media_id) ?? -1
    const prev = idx > 0 ? items![idx - 1] : null
    const next = items && idx >= 0 && idx < items.length - 1 ? items[idx + 1] : null
    return (
      <main className="page" id="main">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16, gap: 12, flexWrap: 'wrap' }}>
          <button className="btn small" onClick={() => { const q = new URLSearchParams(); if (filter) q.set('f', filter); q.set('obs', obs.media.media_id); q.set('e', selected.event_id); navigate(`/?${q}`, { transition: true }) }}>← Review queue</button>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            {idx >= 0 && <span className="meta mono">{idx + 1} of {total.toLocaleString()} in queue</span>}
            <button className="btn small" disabled={!prev} onClick={() => prev && select(prev.media_id, prev.event_id, true)}>Previous</button>
            <button className="btn small" disabled={!next} onClick={() => next && select(next.media_id, next.event_id, true)}>Next</button>
          </div>
        </div>
        <div className="inspector">
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <Viewer obs={obs} selected={selected} onSelect={(e) => select(e.media_id, e.event_id, true)} height={360} showReason={false} />
            {selected.outcome === 'unfamiliar' && selected.cluster !== null && (
              <div className="panel" style={{ padding: 18, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 16, flexWrap: 'wrap' }}>
                <div>
                  <div className="h-card">Part of pattern P{selected.cluster}</div>
                  <div className="meta">{selected.cluster_recordings} recordings · {selected.cluster_recordists} independent recordist{selected.cluster_recordists === 1 ? '' : 's'}. Open the atlas to see the group and challenge it.</div>
                </div>
                <button className="btn amber" onClick={() => navigate(`/atlas?c=${selected.cluster}&focus=${encodeURIComponent(selected.event_id)}`, { transition: true })}>Open in atlas</button>
              </div>
            )}
          </div>
          <Evidence key={selected.event_id} obs={obs} e={selected} onReviewed={loadQueue} />
        </div>
      </main>
    )
  }

  return (
    <main className="page" id="main">
      <div className="desk">
        <section aria-label="Observation viewer">
          <div className="hero-head enter-hero">
            <span className="eyebrow">{study ? `${study.name} · ${study.counts.review_recordings.toLocaleString()} recordings awaiting review` : 'Loading study'}</span>
            <h1 className="h-display">What deserves a second look?</h1>
            {study?.patterns && !filter && (
              <p className="line">
                <strong>{study.patterns.recurring_across_recordists} unfamiliar patterns recur across independent recordists.</strong>{' '}
                {top && top.outcome === 'unfamiliar' && top.cluster !== null
                  ? <>The first, P{top.cluster}, was heard by {top.cluster_recordists} recordists in {top.cluster_recordings} recordings{top.nearest ? <>; the closest any of its calls comes to the library is {top.nearest.similarity.toFixed(2)} similarity ({top.nearest.common_name || top.nearest.species})</> : null}.</>
                  : <>Start at the top of the queue.</>}
              </p>
            )}
            {filter && <p className="line"><strong>{total.toLocaleString()} {FILTERS.find(([k]) => k === filter)?.[1].toLowerCase()} items.</strong> Ranked by the same transparent priority.</p>}
          </div>
          {obs && selected ? (
            <div className="enter-hero" style={{ animationDelay: '80ms' }}>
              <Viewer
                obs={obs}
                selected={selected}
                onSelect={(e) => select(e.media_id, e.event_id, false)}
                height={Math.max(200, Math.min(320, window.innerHeight - 560))}
                actions={<button className="btn primary" onClick={() => select(obs.media.media_id, selected.event_id, true)}>Inspect evidence</button>}
              />
            </div>
          ) : (
            <div className="viewer" style={{ height: 360 }} aria-busy="true" />
          )}
        </section>

        <aside className="queue" aria-label="Ranked review queue">
          <div className="queue-head">
            <h2 className="h-card">Review queue</h2>
            <span className="meta mono">{total.toLocaleString()} items</span>
          </div>
          <div className="filters" role="group" aria-label="Filter by outcome">
            {FILTERS.map(([k, label]) => (
              <button key={k} className="chip" aria-pressed={filter === k} onClick={() => { setFilter(k); navigate(k ? `/?f=${k}` : '/', { replace: true }) }}>
                {label}{k && counts[k as keyof typeof counts] !== undefined ? <span className="mono" style={{ marginLeft: 6, opacity: 0.7 }}>{counts[k as keyof typeof counts]}</span> : null}
              </button>
            ))}
          </div>
          <ul className="qlist" role="listbox" aria-label="Observations ranked by review priority" tabIndex={0} onKeyDown={onKeyList} ref={listRef}>
            {items?.map((i) => (
              <li
                key={i.event_id}
                role="option"
                aria-selected={i.event_id === selected?.event_id}
                className="qitem"
                onClick={() => select(i.media_id, i.event_id, false)}
                onDoubleClick={() => select(i.media_id, i.event_id, true)}
              >
                <span className="rk">{i.position ?? i.rank}</span>
                <div style={{ minWidth: 0 }}>
                  <div className="ttl">{queueTitle(i)}</div>
                  <div className="sub"><OutcomeTag outcome={i.outcome} active={i.event_id === selected?.event_id} /> <span className="mono" style={{ marginLeft: 6 }}>{i.role === 'import' ? 'imported' : `${i.date ?? '—'} · ${i.hour !== null && i.hour !== '' ? `${String(i.hour).padStart(2, '0')}h` : '--h'}`}</span></div>
                  <div className="why">{queueDetail(i)}</div>
                  {i.review && <div className="reviewed">● {i.review.replaceAll('_', ' ')}</div>}
                </div>
                <div style={{ textAlign: 'right' }}>
                  <span className="mono faint" style={{ fontSize: 12 }}>{fmt(i.priority)}</span>
                  <div className="pbar" aria-hidden="true"><i style={{ width: `${Math.min(100, i.priority * 110)}%` }} /></div>
                </div>
              </li>
            ))}
          </ul>
          <p className="meta" style={{ marginTop: 10 }}>Rank is a triage order from transparent evidence contributions, not a probability of discovery. ↑ ↓ to move, Enter to inspect.</p>
        </aside>
      </div>
      {selected && <span className="sr-only" aria-live="polite">{eventLabel(selected)} selected</span>}
    </main>
  )
}

function EmptyDesk({ onImport }: { onImport: () => void }) {
  return (
    <main className="page" id="main">
      <div className="hero-head">
        <span className="eyebrow">No observations yet</span>
        <h1 className="h-display">What deserves a second look?</h1>
      </div>
      <div className="dropzone">
        <p className="h-card">Import a folder of recordings and camera-trap images</p>
        <p className="meta">WAV, MP3, FLAC, OGG, M4A audio · JPEG, PNG, WebP images · CSV or JSON metadata. Every file is checked by signature, size and hash; skipped and duplicate files are listed with reasons.</p>
        <button className="btn primary" onClick={onImport}>Import observations</button>
      </div>
    </main>
  )
}
