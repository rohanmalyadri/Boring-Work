import { Fragment, useEffect, useState } from 'react'
import { api, fmt } from '../api'
import { navigate } from '../lib/router'

interface Row { metric: string; key: string; values: Record<string, number | null>; higher_better: boolean; n: number; note?: string }
interface V {
  status?: string
  reason?: string
  generated_at: string
  command: string
  headline: { label: string; value: number | null; delta: number | null; delta_label: string; n: string; higher_better?: boolean }[]
  methods: { id: string; name: string; desc: string }[]
  table: Row[]
  split: { summary: Record<string, Record<string, number>>; rules: string[] }
  noise_resilience: { status: string; reason?: string; rows?: { condition: string; known_macro_f1: number; abstain: number; noise_like: number; false_known_unknowns?: number; n: number }[]; note?: string }
  missing_modality: { status: string; reason?: string; rows?: { condition: string; accuracy: number; n: number; note?: string }[]; photo_weight?: number; conflicts_test?: number; unknown_photo_suggestion?: { n: number; top1: number | null; top5: number | null } }
  camera_traps?: { status: string; reason?: string; rows?: { metric: string; value: number | null; n: number }[]; note?: string; n_images?: number; n_sequences?: number }
  clustering: { status: string; reason?: string; rows?: { space: string; ari: number; nmi: number; purity: number; n_clusters: number; clustered_frac: number; stability_ari: number; nmi_recordist: number }[]; n_events?: number; n_species?: number; note?: string }
  ranking: { status: string; reason?: string; rows?: { k: number; canopy: number; low_confidence: number; n_true: number }[]; note?: string }
  latency: Record<string, number | string>
  failure_case: { media_id: string; event_id: string; title: string; description: string } | null
  negative_result: string
  conclusion: string
  criteria: { criterion: string; evidence: string; status: string }[]
  requirements: { id: string; requirement: string; implementation: string; evidence: string }[]
  provenance: { dataset: string; licence: string; url: string; counts: string }[]
  ablations?: { name: string; value: number; note: string }[]
}

export function Validation() {
  const [v, setV] = useState<V | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { api.validation().then((x) => setV(x as unknown as V)).catch((e) => setErr(e.message)) }, [])
  if (err) return <main className="page"><p role="alert">Could not load validation: {err}</p></main>
  if (!v) return <main className="page" aria-busy="true" />
  if (v.status === 'not_measured') return <main className="page"><h1 className="h-section">Validation</h1><p className="muted">Not measured: {v.reason}</p></main>
  const best = (r: Row) => {
    const vals = Object.entries(r.values).filter(([, x]) => x !== null) as [string, number][]
    if (!vals.length) return null
    return vals.reduce((a, b) => (r.higher_better ? (b[1] > a[1] ? b : a) : (b[1] < a[1] ? b : a)))[0]
  }

  return (
    <main className="page sheet" id="main">
      <header style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'end', gap: 16, flexWrap: 'wrap' }}>
        <div>
          <span className="eyebrow">Validation · frozen test split · generated {v.generated_at.slice(0, 16).replace('T', ' ')} UTC</span>
          <h1 className="h-display" style={{ fontSize: 'clamp(36px, 3.6vw, 56px)', marginTop: 8 }}>Does Canopy know what it doesn’t know?</h1>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <a className="btn small" href="/api/validation" download="canopy_validation.json">Export JSON</a>
          <button className="btn small" onClick={() => window.print()}>Print</button>
        </div>
      </header>

      <section className="big-metrics" aria-label="Headline results">
        {v.headline.map((h) => (
          <div key={h.label}>
            <div className="v">{h.value === null ? 'n/m' : fmt(h.value)}</div>
            {h.delta !== null && <div className={`d${(h.higher_better === false ? h.delta > 0 : h.delta < 0) ? ' neg' : ''}`}>{h.delta > 0 ? '+' : ''}{fmt(h.delta)} {h.delta_label}</div>}
            <div className="l">{h.label}</div>
            <div className="meta mono">{h.n}</div>
          </div>
        ))}
      </section>

      <section>
        <h2 className="h-section">Baselines versus Canopy, same recordings</h2>
        <p className="muted" style={{ maxWidth: '80ch' }}>All methods see identical test recordings (recordist-disjoint for library species, species-disjoint for unknowns, ESC-50 fold 5 for noise). Thresholds were fitted on the calibration split before the test split was scored.</p>
        <div className="panel" style={{ padding: '6px 18px', overflowX: 'auto' }}>
          <table className="vtable">
            <thead><tr><th>Metric</th>{v.methods.map((m) => <th key={m.id} title={m.desc}>{m.name}</th>)}<th>n</th></tr></thead>
            <tbody>
              {v.table.map((r) => {
                const b = best(r)
                return (
                  <tr key={r.key}>
                    <td>{r.metric}{r.note && <div className="meta">{r.note}</div>}</td>
                    {v.methods.map((m) => <td key={m.id} className={b === m.id ? 'best' : ''}>{r.values[m.id] === null || r.values[m.id] === undefined ? <span className="faint">n/a</span> : fmt(r.values[m.id] as number)}</td>)}
                    <td className="mono faint">{r.n}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <ul className="meta" style={{ marginTop: 10 }}>{v.methods.map((m) => <li key={m.id}><strong style={{ color: 'var(--text)' }}>{m.name}:</strong> {m.desc}</li>)}</ul>
      </section>

      <div className="grid-12">
        <section className="panel" style={{ gridColumn: 'span 6', padding: 22 }}>
          <h2 className="h-card">Noise resilience</h2>
          {v.noise_resilience.status === 'measured' ? (
            <>
              <p className="meta">Test recordings mixed with ESC-50 rain at fixed signal-to-noise ratios. A derived test set, labelled as such; the whole pipeline reruns on every noisy copy.</p>
              <table className="vtable"><thead><tr><th>Condition</th><th>Known F1</th><th>Abstain</th><th>Called noise</th><th>Unknown → known</th><th>n</th></tr></thead>
                <tbody>{v.noise_resilience.rows!.map((r) => <tr key={r.condition}><td>{r.condition}</td><td>{fmt(r.known_macro_f1)}</td><td>{fmt(r.abstain)}</td><td>{fmt(r.noise_like)}</td><td>{r.false_known_unknowns === undefined ? '—' : fmt(r.false_known_unknowns)}</td><td className="mono faint">{r.n}</td></tr>)}</tbody></table>
              {v.noise_resilience.note && <p className="meta">{v.noise_resilience.note}</p>}
            </>
          ) : <p className="muted">Not measured — {v.noise_resilience.reason}</p>}
        </section>
        <section className="panel" style={{ gridColumn: 'span 6', padding: 22 }}>
          <h2 className="h-card">Clustering of unfamiliar calls</h2>
          {v.clustering.status === 'measured' ? (
            <>
              <p className="meta">Test events from species never in the library ({v.clustering.n_events} events, {v.clustering.n_species} species). Agreement with held-out source labels; stability = mean ARI over 80 % subsamples; recordist NMI tests whether recorders drive the grouping.</p>
              <table className="vtable"><thead><tr><th>Space</th><th>ARI</th><th>NMI</th><th>Purity</th><th>Clusters</th><th>Stability</th><th>NMI recordist</th></tr></thead>
                <tbody>{v.clustering.rows!.map((r) => <tr key={r.space}><td>{r.space}</td><td>{fmt(r.ari)}</td><td>{fmt(r.nmi)}</td><td>{fmt(r.purity)}</td><td>{r.n_clusters}</td><td>{fmt(r.stability_ari)}</td><td>{fmt(r.nmi_recordist)}</td></tr>)}</tbody></table>
              {v.clustering.note && <p className="meta">{v.clustering.note}</p>}
            </>
          ) : <p className="muted">Not measured — {v.clustering.reason}</p>}
        </section>
        <section className="panel" style={{ gridColumn: 'span 6', padding: 22 }}>
          <h2 className="h-card">Do the first alerts deserve attention?</h2>
          {v.ranking.status === 'measured' ? (
            <>
              <p className="meta">Share of the top-k review items that are genuinely outside the library (held-out or rare species), Canopy's priority versus ranking by lowest classifier confidence.</p>
              <div className="bars">
                {v.ranking.rows!.map((r) => (
                  <div key={r.k} style={{ display: 'contents' }}>
                    <div className="b"><span>Canopy · top {r.k}</span><span className="track"><i style={{ width: `${100 * r.canopy}%` }} /></span><span>{fmt(r.canopy)}</span></div>
                    <div className="b"><span className="faint">Low confidence · top {r.k}</span><span className="track"><i className="base" style={{ width: `${100 * r.low_confidence}%` }} /></span><span>{fmt(r.low_confidence)}</span></div>
                  </div>
                ))}
              </div>
              {v.ranking.note && <p className="meta">{v.ranking.note}</p>}
            </>
          ) : <p className="muted">Not measured — {v.ranking.reason}</p>}
        </section>
        <section className="panel" style={{ gridColumn: 'span 6', padding: 22 }}>
          <h2 className="h-card">Sound + photo of the same observation</h2>
          {v.missing_modality.status === 'measured' ? (
            <>
              <p className="meta">Test recordings of library species whose iNaturalist observation also carries a photo. Top-1 species accuracy when a modality is missing.</p>
              <table className="vtable"><thead><tr><th>Input</th><th>Top-1 accuracy</th><th>n</th></tr></thead>
                <tbody>{v.missing_modality.rows!.map((r) => <tr key={r.condition}><td>{r.condition}{r.note && <div className="meta">{r.note}</div>}</td><td>{fmt(r.accuracy)}</td><td className="mono faint">{r.n}</td></tr>)}</tbody></table>
              {v.missing_modality.unknown_photo_suggestion && v.missing_modality.unknown_photo_suggestion.n > 0 && (
                <p className="meta">For unfamiliar calls of held-out species with a photo, BioCLIP 2 over the regional checklist names the true species first in {fmt(v.missing_modality.unknown_photo_suggestion.top1 ?? 0)} and within its top five in {fmt(v.missing_modality.unknown_photo_suggestion.top5 ?? 0)} of {v.missing_modality.unknown_photo_suggestion.n} cases — a lead for the reviewer, never an automatic label.</p>
              )}
              {v.missing_modality.conflicts_test !== undefined && <p className="meta">Confident audio–photo disagreements in test: {v.missing_modality.conflicts_test} (shown as conflicts, not averaged away).</p>}
            </>
          ) : <p className="muted">Fusion not measured — {v.missing_modality.reason}</p>}
        </section>
        <section className="panel" style={{ gridColumn: 'span 6', padding: 22 }}>
          <h2 className="h-card">Camera traps — a separate image study</h2>
          {v.camera_traps && v.camera_traps.status === 'measured' ? (
            <>
              <p className="meta">{v.camera_traps.n_images} SWG camera-trap images from {v.camera_traps.n_sequences} sequences (Vietnam and Laos). MegaDetector v6 finds the animal; BioCLIP 2 names it among the annotated species or abstains.</p>
              <table className="vtable"><tbody>{v.camera_traps.rows!.map((r) => <tr key={r.metric}><td>{r.metric}</td><td>{r.value === null ? 'n/a' : fmt(r.value)}</td><td className="mono faint">{r.n}</td></tr>)}</tbody></table>
              {v.camera_traps.note && <p className="meta">{v.camera_traps.note}</p>}
            </>
          ) : <p className="muted">Not measured — {v.camera_traps?.reason ?? 'image pipeline not run'}</p>}
        </section>
        <section className="panel" style={{ gridColumn: 'span 6', padding: 22 }}>
          <h2 className="h-card">Latency on this host</h2>
          <dl className="kv" style={{ marginTop: 14 }}>
            {Object.entries(v.latency).map(([k, x]) => <Fragment key={k}><dt>{k}</dt><dd>{typeof x === 'number' ? fmt(x) : x}</dd></Fragment>)}
          </dl>
        </section>
      </div>

      {v.failure_case && (
        <section className="panel" style={{ padding: 22, borderColor: 'rgba(244,187,114,0.35)' }}>
          <span className="eyebrow" style={{ color: 'var(--amber)' }}>A genuine failure</span>
          <h2 className="h-card" style={{ fontSize: 20, marginTop: 6 }}>{v.failure_case.title}</h2>
          <p className="muted" style={{ maxWidth: '86ch' }}>{v.failure_case.description}</p>
          <button className="btn small" onClick={() => navigate(`/observation/${v.failure_case!.media_id}?e=${encodeURIComponent(v.failure_case!.event_id)}`, { transition: true })}>Open this case</button>
        </section>
      )}

      <div className="grid-12">
        <section style={{ gridColumn: 'span 6' }}>
          <h2 className="h-card">Negative result</h2>
          <p className="muted">{v.negative_result}</p>
        </section>
        <section style={{ gridColumn: 'span 6' }}>
          <h2 className="h-card">Research conclusion</h2>
          <p className="muted">{v.conclusion}</p>
        </section>
      </div>

      {v.ablations && v.ablations.length > 0 && (
        <section>
          <h2 className="h-card">Design choices, measured on the calibration split</h2>
          <table className="vtable"><tbody>{v.ablations.map((a) => <tr key={a.name}><td>{a.name}<div className="meta">{a.note}</div></td><td>{fmt(a.value)}</td></tr>)}</tbody></table>
        </section>
      )}

      <section>
        <h2 className="h-section">Evaluation criteria</h2>
        {v.criteria.map((c) => (
          <div className="crit" key={c.criterion}>
            <h4>{c.criterion} <span className={`tag ${c.status === 'measured' ? 'o-known' : 'o-ambiguous'}`} style={{ marginLeft: 6 }}>{c.status}</span></h4>
            <p style={{ margin: 0 }} className="muted">{c.evidence}</p>
          </div>
        ))}
      </section>

      <section>
        <h2 className="h-section">Requirements A–F</h2>
        <div className="panel" style={{ padding: '4px 18px', overflowX: 'auto' }}>
          <table className="vtable"><thead><tr><th>Requirement</th><th style={{ textAlign: 'left' }}>Implementation</th><th style={{ textAlign: 'left' }}>Evidence</th></tr></thead>
            <tbody>{v.requirements.map((r) => <tr key={r.id + r.requirement}><td><span className="mono" style={{ color: 'var(--amber)' }}>{r.id}</span> {r.requirement}</td><td style={{ textAlign: 'left' }}>{r.implementation}</td><td style={{ textAlign: 'left' }} className="muted">{r.evidence}</td></tr>)}</tbody></table>
        </div>
      </section>

      <div className="grid-12">
        <section style={{ gridColumn: 'span 7' }}>
          <h2 className="h-card">Data provenance</h2>
          <table className="vtable"><tbody>{v.provenance.map((p) => <tr key={p.dataset}><td><a href={p.url} target="_blank" rel="noreferrer">{p.dataset}</a><div className="meta">{p.licence}</div></td><td className="mono" style={{ fontSize: 13 }}>{p.counts}</td></tr>)}</tbody></table>
          <h3 className="h-card" style={{ marginTop: 18 }}>Split</h3>
          <ul className="meta">{v.split.rules.map((r) => <li key={r}>{r}</li>)}</ul>
        </section>
        <section style={{ gridColumn: 'span 5' }}>
          <h2 className="h-card">Reproduce</h2>
          <div className="code">{v.command}</div>
        </section>
      </div>
    </main>
  )
}
