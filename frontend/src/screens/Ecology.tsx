import { useEffect, useMemo, useRef, useState } from 'react'
import { api, fmt } from '../api'
import type { Trends, TrendBin } from '../api'

// Chart palette validated for the dark surface (#141C19): CVD + normal-vision separation, lightness band, contrast.
const C_UNF = '#4E9FE0'
const C_KNOWN = '#6BAE5E'
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

function useNarrow() {
  const q = '(max-width: 600px)'
  const [m, setM] = useState(() => window.matchMedia(q).matches)
  useEffect(() => {
    const mq = window.matchMedia(q)
    const on = () => setM(mq.matches)
    mq.addEventListener('change', on)
    return () => mq.removeEventListener('change', on)
  }, [])
  return m
}

interface Tip { x: number; y: number; lines: string[] }

function useTip() {
  const [tip, setTip] = useState<Tip | null>(null)
  const el = tip ? (
    <div className="chart-tip" style={{ left: tip.x, top: tip.y }} role="status">
      {tip.lines.map((l, i) => <div key={i} className={i === 0 ? 'tt' : undefined}>{l}</div>)}
    </div>
  ) : null
  return { tip: el, setTip }
}

function ShareChart({ bins, label, tickLabel, minN = 10 }: { bins: TrendBin[]; label: string; tickLabel: (b: number) => string; minN?: number }) {
  const narrow = useNarrow()
  const W = narrow ? 360 : 640, H = narrow ? 240 : 220, P = { l: 36, r: narrow ? 76 : 92, t: 12, b: 26 }
  const { tip, setTip } = useTip()
  const ref = useRef<HTMLDivElement>(null)
  const n = bins.length
  const x = (i: number) => P.l + (i / (n - 1)) * (W - P.l - P.r)
  const y = (v: number) => P.t + (1 - v) * (H - P.t - P.b)
  const ok = (b: TrendBin) => b.recordings >= minN
  const path = (key: 'unfamiliar_share' | 'known_share') => {
    let d = ''
    let pen = false
    bins.forEach((b, i) => {
      const v = b[key]
      if (!ok(b) || v === null) { pen = false; return }
      d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`
      pen = true
    })
    return d
  }
  const last = (key: 'unfamiliar_share' | 'known_share') => {
    for (let i = n - 1; i >= 0; i--) if (ok(bins[i]) && bins[i][key] !== null) return { i, v: bins[i][key] as number }
    return null
  }
  const lu = last('unfamiliar_share'), lk = last('known_share')
  const maxE = Math.max(...bins.map((b) => b.recordings), 1)
  const [hover, setHover] = useState<number | null>(null)
  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    const px = ((e.clientX - r.left) / r.width) * W
    const i = Math.max(0, Math.min(n - 1, Math.round(((px - P.l) / (W - P.l - P.r)) * (n - 1))))
    setHover(i)
    const b = bins[i]
    const host = ref.current!.getBoundingClientRect()
    setTip({
      x: e.clientX - host.left + 14, y: e.clientY - host.top - 10,
      lines: [tickLabel(b.bin), `${b.recordings} recordings`,
        ok(b) ? `Unfamiliar calls in ${fmt((b.unfamiliar_share ?? 0) * 100, 0)}%` : `Fewer than ${minN} recordings: not plotted`,
        ...(ok(b) ? [`A known species in ${fmt((b.known_share ?? 0) * 100, 0)}%`] : [])],
    })
  }
  return (
    <div className="chart" ref={ref}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} onPointerMove={onMove} onPointerLeave={() => { setHover(null); setTip(null) }}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line x1={P.l} x2={W - P.r} y1={y(v)} y2={y(v)} className="grid" />
            <text x={P.l - 8} y={y(v) + 4} textAnchor="end" className="axis">{v * 100}%</text>
          </g>
        ))}
        {bins.map((b, i) => (
          <rect key={i} x={x(i) - 3} width={6} y={H - P.b - 2 - (b.recordings / maxE) * 30} height={(b.recordings / maxE) * 30} rx={2} className="effort" />
        ))}
        {bins.map((b, i) => ((n <= 12 ? (!narrow || i % 2 === 0) : i % (narrow ? 6 : 3) === 0) ? <text key={i} x={x(i)} y={H - 8} textAnchor="middle" className="axis">{tickLabel(b.bin)}</text> : null))}
        {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={P.t} y2={H - P.b} className="crosshair" />}
        <path d={path('known_share')} fill="none" stroke={C_KNOWN} strokeWidth={2} strokeLinejoin="round" />
        <path d={path('unfamiliar_share')} fill="none" stroke={C_UNF} strokeWidth={2} strokeLinejoin="round" />
        {bins.map((b, i) => ok(b) && b.unfamiliar_share !== null ? <circle key={`u${i}`} cx={x(i)} cy={y(b.unfamiliar_share)} r={hover === i ? 4.5 : 2.5} fill={C_UNF} stroke="var(--panel)" strokeWidth={2} /> : null)}
        {bins.map((b, i) => ok(b) && b.known_share !== null ? <circle key={`k${i}`} cx={x(i)} cy={y(b.known_share)} r={hover === i ? 4.5 : 2.5} fill={C_KNOWN} stroke="var(--panel)" strokeWidth={2} /> : null)}
        {lu && <text x={x(lu.i) + 10} y={y(lu.v) + 4} className="dlabel">unfamiliar</text>}
        {lk && <text x={x(lk.i) + 10} y={y(lk.v) + 4 + (lu && Math.abs(y(lu.v) - y(lk.v)) < 14 ? 14 : 0)} className="dlabel">known</text>}
      </svg>
      {tip}
      <p className="meta chart-foot">Lines: share of recordings in each bin with at least one such call. Grey bars: recording effort (how many recordings fall in the bin). Bins with fewer than {minN} recordings are not plotted.</p>
    </div>
  )
}

function Heatmap({ rows, bins, names, binLabel }: { rows: Trends['species_diel']['rows']; bins: number[]; names: Record<string, string>; binLabel: (b: number) => string }) {
  const { tip, setTip } = useTip()
  const ref = useRef<HTMLDivElement>(null)
  const max = Math.max(...rows.flatMap((r) => r.per100.map((v) => v ?? 0)), 1)
  return (
    <div className="chart" ref={ref}>
      <div className="heat" style={{ gridTemplateColumns: `minmax(150px, 2fr) repeat(${bins.length}, minmax(20px, 1fr))` }} role="table" aria-label="Detections per 100 recordings by species and time bin">
        <div role="row" style={{ display: 'contents' }}>
          <div role="columnheader" />
          {bins.map((b) => <div role="columnheader" key={b} className="axis hc">{binLabel(b)}</div>)}
        </div>
        {rows.map((r) => (
          <div role="row" key={r.species} style={{ display: 'contents' }}>
            <div role="rowheader" className="hn">{names[r.species] || r.species}<span className="faint mono"> {r.total}</span></div>
            {r.per100.map((v, i) => (
              <div role="cell" key={i} className="hcell" aria-label={`${names[r.species]}, ${binLabel(bins[i])}: ${v === null ? 'no recordings' : `${fmt(v, 1)} per 100 recordings`}`}
                style={{ background: v === null ? 'transparent' : `rgba(107, 174, 94, ${0.06 + 0.94 * (v / max)})`, outline: v === null ? '1px dashed var(--line)' : undefined }}
                onPointerEnter={(e) => { const h = ref.current!.getBoundingClientRect(); const c = e.currentTarget.getBoundingClientRect(); setTip({ x: c.left - h.left + c.width + 6, y: c.top - h.top - 4, lines: [names[r.species] || r.species, binLabel(bins[i]), v === null ? 'No recordings in this bin' : `${fmt(v, 1)} per 100 recordings (${r.counts[i]} recordings)`] }) }}
                onPointerLeave={() => setTip(null)} />
            ))}
          </div>
        ))}
      </div>
      {tip}
      <div className="legend-seq"><span className="meta">0</span><span className="ramp" /><span className="meta">{fmt(max, 0)} per 100 recordings</span></div>
    </div>
  )
}

function Forest({ rows }: { rows: Trends['correlations'] }) {
  const W = 300, x = (r: number) => ((r + 1) / 2) * W
  return (
    <table className="vtable forest">
      <thead><tr><th>Relationship (across site cells)</th><th className="fcol">Spearman ρ with 95% CI
        <svg viewBox={`-10 0 ${W + 20} 14`} width="100%" height="14" aria-hidden="true" style={{ display: 'block', marginTop: 4 }}>
          {[-1, -0.5, 0, 0.5, 1].map((v) => <text key={v} x={x(v)} y={11} textAnchor="middle" className="fx">{v > 0 ? `+${v}` : v}</text>)}
        </svg></th><th>ρ</th><th>n</th></tr></thead>
      <tbody>
        {rows.map((c) => (
          <tr key={c.x + c.y}>
            <td><div>{c.x} <span className="faint">vs</span> {c.y}</div><div className="meta">{c.verdict} {c.why}</div></td>
            <td>
              {c.rho !== null && (
                <svg viewBox={`-10 0 ${W + 20} 24`} width="100%" height="24" aria-label={`rho ${c.rho}, CI ${c.lo} to ${c.hi}`}>
                  {[-1, -0.5, 0.5, 1].map((v) => <line key={v} x1={x(v)} x2={x(v)} y1={4} y2={20} className="ftick" />)}
                  <line x1={x(0)} x2={x(0)} y1={0} y2={24} className="zero" />
                  <line x1={x(c.lo!)} x2={x(c.hi!)} y1={12} y2={12} stroke="var(--text)" strokeWidth={2} strokeLinecap="round" />
                  <circle cx={x(c.rho)} cy={12} r={5} fill={(c.lo! > 0 || c.hi! < 0) ? 'var(--text)' : 'var(--panel)'} stroke="var(--text)" strokeWidth={2} />
                </svg>
              )}
            </td>
            <td className="mono">{c.rho === null ? '—' : fmt(c.rho)}</td>
            <td className="mono faint">{c.n}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function CellMap({ cells, minN }: { cells: Trends['cells']; minN: number }) {
  const { tip, setTip } = useTip()
  const ref = useRef<HTMLDivElement>(null)
  const pts = cells.filter((c) => c.lat !== null && c.lon !== null)
  const lat = pts.map((c) => c.lat as number), lon = pts.map((c) => c.lon as number)
  const [la0, la1, lo0, lo1] = [Math.min(...lat) - 0.3, Math.max(...lat) + 0.3, Math.min(...lon) - 0.3, Math.max(...lon) + 0.3]
  const H = 460, W = Math.max(220, (H * (lo1 - lo0)) / (la1 - la0))
  const X = (v: number) => ((v - lo0) / (lo1 - lo0)) * W, Y = (v: number) => H - ((v - la0) / (la1 - la0)) * H
  const maxR = Math.max(...pts.map((c) => c.recordings), 1)
  return (
    <div className="chart" ref={ref} style={{ maxWidth: 420 }}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Site cells by recording effort and share of unfamiliar calls">
        {[...Array(Math.ceil(la1) - Math.floor(la0))].map((_, i) => { const v = Math.floor(la0) + i; return v > la0 && v < la1 ? <line key={v} x1={0} x2={W} y1={Y(v)} y2={Y(v)} className="grid" /> : null })}
        {pts.sort((a, b) => b.recordings - a.recordings).map((c) => {
          const big = c.recordings >= minN
          return (
            <circle key={c.site_id} cx={X(c.lon as number)} cy={Y(c.lat as number)} r={2.5 + 8 * Math.sqrt(c.recordings / maxR)}
              fill={big ? `rgba(78, 159, 224, ${0.15 + 0.85 * c.unfamiliar_share})` : 'transparent'} stroke={big ? 'var(--panel)' : 'var(--line-2)'} strokeWidth={big ? 2 : 1}
              onPointerEnter={(e) => { const h = ref.current!.getBoundingClientRect(); setTip({ x: e.clientX - h.left + 12, y: e.clientY - h.top - 8, lines: [`Cell ${c.site_id}`, `${c.recordings} recordings · ${c.richness} species detected`, `Unfamiliar calls in ${fmt(c.unfamiliar_share * 100, 0)}% of recordings`, c.rarefied_richness === null ? `Too few recordings to rarefy` : `${fmt(c.rarefied_richness, 1)} species per 5 recordings`] }) }}
              onPointerLeave={() => setTip(null)} />
          )
        })}
        {[...Array(Math.ceil(la1) - Math.floor(la0))].map((_, i) => { const v = Math.floor(la0) + i; return v > la0 && v < la1 ? <text key={v} x={4} y={Y(v) - 4} className="axis lat">{v}°N</text> : null })}
      </svg>
      {tip}
      <p className="meta chart-foot">0.25° cells. Size: recordings. Fill: share of recordings with unfamiliar calls (more opaque = higher). Hollow: fewer than {minN} recordings, left out of correlations.</p>
    </div>
  )
}

export function Ecology() {
  const [t, setT] = useState<Trends | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [axis, setAxis] = useState<'diel' | 'monthly'>('diel')
  const [table, setTable] = useState(false)
  useEffect(() => { api.trends().then(setT).catch((e) => setErr(e.message)) }, [])
  const monthLabel = (b: number) => MONTHS[b - 1]
  const hourLabel = (b: number) => `${String(b).padStart(2, '0')}h`
  const heat = useMemo(() => t ? (axis === 'diel' ? t.species_diel : t.species_monthly) : null, [t, axis])
  if (err) return <main className="page"><p role="alert">Could not load trends: {err}</p></main>
  if (!t) return <main className="page" aria-busy="true"><p className="muted">Measuring trends…</p></main>
  if (t.status !== 'measured') return <main className="page"><p className="muted">Not measured: {t.reason}</p></main>
  return (
    <main className="page sheet" id="main">
      <header>
        <span className="eyebrow">Biodiversity trends · ecological correlations</span>
        <h1 className="h-display" style={{ fontSize: 'clamp(36px, 3.6vw, 56px)', marginTop: 8 }}>When, where, and with whom?</h1>
        <p className="lede" style={{ maxWidth: 820 }}>{t.scope}</p>
      </header>

      <div className="grid-12">
        <section className="panel" style={{ gridColumn: 'span 12', padding: 22 }}>
          <div className="row-between">
            <h2 className="h-card">Daily and seasonal rhythm</h2>
            <div className="ab" role="group" aria-label="Time axis">
              <button aria-pressed={axis === 'diel'} onClick={() => setAxis('diel')}>Hour of day</button>
              <button aria-pressed={axis === 'monthly'} onClick={() => setAxis('monthly')}>Month</button>
            </div>
          </div>
          <div className="two">
            <ShareChart key={axis} bins={axis === 'diel' ? t.diel : t.monthly} label={`Share of recordings with unfamiliar and known calls by ${axis === 'diel' ? 'hour' : 'month'}`} tickLabel={axis === 'diel' ? hourLabel : monthLabel} />
            {heat && <div>
              <h3 className="h-sub">Top species, per 100 recordings</h3>
              <Heatmap rows={heat.rows} bins={heat.bins} names={t.species_names} binLabel={axis === 'diel' ? (b) => `${String(b).padStart(2, '0')}–${String(b + 3).padStart(2, '0')}h` : monthLabel} />
            </div>}
          </div>
        </section>

        <section className="panel" style={{ gridColumn: 'span 7', padding: 22 }}>
          <h2 className="h-card">Ecological correlations</h2>
          <p className="meta">Each row asks one question of the site cells. A filled dot means the 95% bootstrap CI excludes zero. The first two rows show why effort must be removed before places are compared.</p>
          <Forest rows={t.correlations} />
        </section>
        <section className="panel" style={{ gridColumn: 'span 5', padding: 22 }}>
          <h2 className="h-card">Where recordings come from</h2>
          <CellMap cells={t.cells} minN={t.min_cell_recordings} />
        </section>

        <section className="panel" style={{ gridColumn: 'span 7', padding: 22 }}>
          <h2 className="h-card">Species heard together</h2>
          <p className="meta">Pairs of library species Canopy named in the same recording, at least three times. PMI above 0 means they co-occur more often than their separate frequencies predict.</p>
          {t.cooccurrence.length ? (
            <table className="vtable">
              <thead><tr><th>Pair</th><th>Together</th><th>Each alone</th><th>PMI</th></tr></thead>
              <tbody>{t.cooccurrence.map((p) => <tr key={p.a + p.b}><td>{p.a_name} <span className="faint">+</span> {p.b_name}</td><td className="mono">{p.together}</td><td className="mono faint">{p.a_total} · {p.b_total}</td><td className="mono">{fmt(p.pmi)}</td></tr>)}</tbody>
            </table>
          ) : <p className="muted">No pair occurs together three or more times.</p>}
        </section>
        <section className="panel" style={{ gridColumn: 'span 5', padding: 22 }}>
          <h2 className="h-card">Read these with care</h2>
          <ul className="caveats">{t.caveats.map((c) => <li key={c}>{c}</li>)}</ul>
          <button className="btn small" onClick={() => setTable((x) => !x)} aria-expanded={table}>{table ? 'Hide' : 'Show'} the data as a table</button>
        </section>
        {table && (
          <section className="panel" style={{ gridColumn: 'span 12', padding: 22 }}>
            <h2 className="h-card">Bins ({axis === 'diel' ? 'hour of day' : 'month'})</h2>
            <table className="vtable"><thead><tr><th>Bin</th><th>Recordings</th><th>Unfamiliar share</th><th>Known share</th><th>Noise-only share</th></tr></thead>
              <tbody>{(axis === 'diel' ? t.diel : t.monthly).map((b) => <tr key={b.bin}><td>{axis === 'diel' ? hourLabel(b.bin) : monthLabel(b.bin)}</td><td className="mono">{b.recordings}</td><td className="mono">{fmt(b.unfamiliar_share)}</td><td className="mono">{fmt(b.known_share)}</td><td className="mono">{fmt(b.noise_share)}</td></tr>)}</tbody></table>
          </section>
        )}
      </div>
    </main>
  )
}
