import { useEffect, useMemo, useRef, useState } from 'react'
import { api, fmt } from '../api'
import type { CameraGallery, CameraItem } from '../api'

type Decision = CameraItem['decision']
const DECISION: Record<Decision, { label: string; short: string; cls: string; symbol: string }> = {
  named: { label: 'Species named', short: 'Named', cls: 'o-known', symbol: '●' },
  animal_unnamed: { label: 'Animal, species withheld', short: 'Withheld', cls: 'o-ambiguous', symbol: '○' },
  empty: { label: 'No animal detected', short: 'Empty', cls: 'o-noise', symbol: '×' },
}
const pretty = (s: string) => s.replace(/_group$/, '').replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())
const annotations = (it: CameraItem) => (it.annotation ?? '').split('|').filter(Boolean)

/** Does the dataset's own annotation agree with Canopy's decision? Shown for evaluation only. */
function agreement(it: CameraItem): 'agrees' | 'differs' | null {
  const a = annotations(it)
  if (!a.length) return null
  if (it.decision === 'named') return a.includes(it.species_top[0]?.label) ? 'agrees' : 'differs'
  if (it.decision === 'empty') return a.includes('empty') ? 'agrees' : 'differs'
  return null
}

function Boxed({ it, w, selected }: { it: CameraItem; w: 320 | 640; selected?: boolean }) {
  return (
    <div className="ct-img">
      <img src={`${it.url}?w=${w}`} alt={`Camera-trap frame from ${it.camera}, ${it.datetime ?? 'time unknown'}`} loading="lazy" decoding="async" />
      <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
        {it.boxes.map((b, i) => {
          const [x0, y0, x1, y1] = b.xyxy_norm
          return <rect key={i} x={x0} y={y0} width={x1 - x0} height={y1 - y0} rx={0.01} className={`ct-box${selected ? ' sel' : ''}${b.cls !== 'animal' ? ' other' : ''}`} vectorEffect="non-scaling-stroke" />
        })}
      </svg>
    </div>
  )
}

function HourBars({ byHour }: { byHour: Record<string, number> }) {
  const [hover, setHover] = useState<number | null>(null)
  const vals = Array.from({ length: 24 }, (_, h) => byHour[String(h)] ?? 0)
  const max = Math.max(...vals, 1)
  const W = 720, H = 180, P = { l: 28, r: 8, t: 18, b: 22 }
  const bw = (W - P.l - P.r) / 24
  const y = (v: number) => P.t + (1 - v / max) * (H - P.t - P.b)
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Frames with an animal by hour of day" onPointerLeave={() => setHover(null)}>
        {[0, Math.round(max / 2), max].map((v) => (
          <g key={v}><line x1={P.l} x2={W - P.r} y1={y(v)} y2={y(v)} className="grid" /><text x={P.l - 6} y={y(v) + 4} textAnchor="end" className="axis">{v}</text></g>
        ))}
        {vals.map((v, h) => (
          <g key={h} onPointerEnter={() => setHover(h)}>
            <rect x={P.l + h * bw} y={P.t} width={bw} height={H - P.t - P.b} fill="transparent" />
            {v > 0 && <rect x={P.l + h * bw + 1} y={y(v)} width={bw - 2} height={H - P.b - y(v)} rx={2} fill={hover === h ? 'var(--text)' : '#6BAE5E'} />}
            {h % 6 === 0 && <text x={P.l + h * bw + bw / 2} y={H - 6} textAnchor="middle" className="axis">{String(h).padStart(2, '0')}h</text>}
          </g>
        ))}
        {hover !== null && (
          <text x={Math.min(W - P.r - 4, Math.max(P.l + 4, P.l + hover * bw + bw / 2))} y={12} textAnchor="middle" className="dlabel">
            {String(hover).padStart(2, '0')}:00–{String(hover + 1).padStart(2, '0')}:00 · {vals[hover]} frame{vals[hover] === 1 ? '' : 's'}
          </text>
        )}
      </svg>
    </div>
  )
}

export function CameraTraps() {
  const [g, setG] = useState<CameraGallery | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [filter, setFilter] = useState<Decision | 'all'>('named')
  const [sel, setSel] = useState<string | null>(null)
  const [shown, setShown] = useState(24)
  const detailRef = useRef<HTMLElement>(null)
  useEffect(() => { api.cameraTraps().then(setG).catch((e) => setErr(e.message)) }, [])
  const items = useMemo(() => (g ? g.items.filter((i) => filter === 'all' || i.decision === filter) : []), [g, filter])
  const cur = g?.items.find((i) => i.media_id === sel) ?? items[0] ?? null

  if (err) return <main className="page"><p role="alert">Could not load camera traps: {err}</p></main>
  if (!g) return <main className="page" aria-busy="true"><p className="muted">Loading camera traps…</p></main>
  const t = g.thresholds
  const ag = cur ? agreement(cur) : null
  const pick = (id: string) => {
    setSel(id)
    if (window.matchMedia('(max-width: 1180px)').matches) detailRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  return (
    <main className="page sheet" id="main">
      <header>
        <span className="eyebrow">Camera-trap observations</span>
        <h1 className="h-display" style={{ fontSize: 'clamp(36px, 3.6vw, 56px)', marginTop: 8 }}>What walked past the camera?</h1>
        <p className="lede" style={{ maxWidth: 820 }}>
          {g.n_images} frames from {g.n_sequences} trigger sequences at {g.n_cameras} camera stations. MegaDetector decides whether an animal is present; BioCLIP names it only when its probability clears a threshold fitted on the calibration split. {g.note}
        </p>
      </header>

      <section className="big-metrics" aria-label="Frame decisions">
        <div><div className="v">{g.n_images}</div><div className="l">Frames analysed</div><div className="meta mono">{g.n_cameras} stations</div></div>
        {(['named', 'animal_unnamed', 'empty'] as Decision[]).map((d) => (
          <div key={d}><div className="v">{g.counts[d] ?? 0}</div><div className="l">{DECISION[d].label}</div><div className="meta mono">{fmt(((g.counts[d] ?? 0) / g.n_images) * 100, 0)}% of frames</div></div>
        ))}
      </section>

      <div className="ct-layout">
        <section aria-label="Frames">
          <div className="row-between" style={{ marginBottom: 14 }}>
            <h2 className="h-card">Frames <span className="faint mono">{items.length}</span></h2>
            <div className="ab" role="group" aria-label="Filter by decision">
              {(['named', 'animal_unnamed', 'empty', 'all'] as const).map((d) => (
                <button key={d} aria-pressed={filter === d} onClick={() => { setFilter(d); setSel(null); setShown(24) }}>{d === 'all' ? 'All' : DECISION[d].short}</button>
              ))}
            </div>
          </div>
          <ul className="ct-grid">
            {items.slice(0, shown).map((it) => (
              <li key={it.media_id}>
                <button className={`ct-card${cur?.media_id === it.media_id ? ' active' : ''}`} onClick={() => pick(it.media_id)} aria-pressed={cur?.media_id === it.media_id}>
                  <Boxed it={it} w={320} selected={cur?.media_id === it.media_id} />
                  <span className="ct-cap">
                    <span className="nm">{it.decision === 'named' ? pretty(it.label) : DECISION[it.decision].short}</span>
                    <span className="mono faint">{it.decision === 'empty' ? '—' : fmt(it.animal_conf)}</span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
          {items.length > shown && (
            <div style={{ display: 'flex', justifyContent: 'center', marginTop: 16 }}>
              <button className="btn" onClick={() => setShown((n) => n + 48)}>Show more frames <span className="faint mono">{shown} of {items.length}</span></button>
            </div>
          )}
        </section>

        {cur && (
          <aside className="panel ct-detail" ref={detailRef} aria-label="Selected frame">
            <Boxed it={cur} w={640} selected />
            <div style={{ padding: '16px 20px 20px', display: 'grid', gap: 14 }}>
              <div>
                <span className={`tag ${DECISION[cur.decision].cls}`}><span className="sym">{DECISION[cur.decision].symbol}</span>{DECISION[cur.decision].label}</span>
                <h2 className="h-section" style={{ marginTop: 10, fontSize: 26 }}>{cur.decision === 'named' ? pretty(cur.label) : cur.label}</h2>
                <p className="meta mono" style={{ marginTop: 4 }}>{cur.camera} · {cur.datetime ?? 'time unknown'} · {cur.sequence}</p>
              </div>
              <div>
                <h3 className="h-sub">Why this decision</h3>
                <p className="evidence-lead" style={{ fontSize: 15 }}>
                  {cur.decision === 'empty'
                    ? <>MegaDetector's best animal box scored {fmt(cur.animal_conf)}, below the detection threshold of {fmt(t.t_detection)}. Canopy calls the frame empty and does not try to name anything.</>
                    : cur.decision === 'named'
                      ? <>MegaDetector found an animal at {fmt(cur.animal_conf)} (threshold {fmt(t.t_detection)}). On the cropped box, BioCLIP's top name has probability {fmt(cur.species_top[0]?.p)}, which clears the naming threshold of {fmt(t.t_name)}.</>
                      : <>MegaDetector found an animal at {fmt(cur.animal_conf)} (threshold {fmt(t.t_detection)}), but BioCLIP's top name reaches only {fmt(cur.species_top[0]?.p)}, below {fmt(t.t_name)}. Canopy reports an animal and withholds the species.</>}
                </p>
              </div>
              {cur.species_top.length > 0 && cur.decision !== 'empty' && (
                <div>
                  <h3 className="h-sub">BioCLIP zero-shot, top three (probability over the dataset's classes)</h3>
                  <div className="bars ct-bars">
                    {cur.species_top.map((s) => (
                      <div className="b" key={s.label}>
                        <span>{pretty(s.name)}</span>
                        <span className="track" style={{ position: 'relative' }}>
                          <i style={{ width: `${s.p * 100}%` }} />
                          <b className="thr" style={{ left: `${t.t_name * 100}%` }} title={`Naming threshold ${fmt(t.t_name)}`} />
                        </span>
                        <span>{fmt(s.p)}</span>
                      </div>
                    ))}
                  </div>
                  <p className="meta" style={{ marginTop: 6 }}>Tick: naming threshold {fmt(t.t_name)}.</p>
                </div>
              )}
              <div className="ct-annot">
                <span className="eyebrow">Dataset annotation · evaluation only</span>
                <div>{annotations(cur).map(pretty).join(', ') || 'none'}{ag && <span className={`ct-ag ${ag}`}>{ag === 'agrees' ? 'agrees with Canopy' : 'differs from Canopy'}</span>}</div>
                <p className="meta">Annotations are used to score Canopy, never to make the decision shown above.</p>
              </div>
              <p className="meta">{cur.attribution} · {cur.license}{cur.sharpness != null ? ` · sharpness ${Math.round(cur.sharpness)}` : ''}</p>
            </div>
          </aside>
        )}
      </div>

      <div className="grid-12">
        <section className="panel" style={{ gridColumn: 'span 7', padding: 22 }}>
          <h2 className="h-card">When animals were caught on camera</h2>
          <p className="meta">Frames with an animal box at or above {fmt(t.t_detection)}, by local hour. One trigger sequence can contribute several frames.</p>
          <HourBars byHour={g.animal_by_hour} />
        </section>
        <section className="panel" style={{ gridColumn: 'span 5', padding: 22 }}>
          <h2 className="h-card">Species Canopy named</h2>
          <p className="meta">Frames per committed name, across all {g.n_images} frames.</p>
          <div className="bars ct-bars" style={{ marginTop: 12 }}>
            {Object.entries(g.named_species).map(([k, v]) => {
              const mx = Math.max(...Object.values(g.named_species))
              return <div className="b" key={k}><span>{pretty(k)}</span><span className="track"><i style={{ width: `${(v / mx) * 100}%`, background: '#6BAE5E' }} /></span><span>{v}</span></div>
            })}
          </div>
        </section>
        {g.evaluation && (
          <section className="panel" style={{ gridColumn: 'span 12', padding: 22 }}>
            <h2 className="h-card">How far to trust these frames</h2>
            <p className="meta">{g.evaluation.note} Scored against the dataset's own annotations.</p>
            <div className="ct-eval">
              {g.evaluation.rows.map((r) => (
                <div key={r.metric}><div className="v mono">{r.value === null ? 'n/m' : `${fmt(r.value * 100, 0)}%`}</div><div className="l">{r.metric}</div><div className="meta mono">n = {r.n}</div></div>
              ))}
            </div>
          </section>
        )}
      </div>
    </main>
  )
}
