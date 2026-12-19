import { useState } from 'react'
import type { ImageAnalysis, Contrib, EventDetail, Observation } from '../api'
import { api, fmt, fmtHz } from '../api'
import { OutcomeTag } from './Mark'

const CONTRIB_LABEL: Record<keyof Contrib, string> = {
  biological_evidence: 'Biological evidence',
  novelty: 'Novelty',
  independent_recurrence: 'Independent recurrence',
  quality: 'Recording quality',
  corroboration: 'Corroboration',
  artefact_penalty: 'Artefact penalty',
}

export function Contributions({ contrib, priority }: { contrib: Contrib | Partial<Contrib>; priority?: number }) {
  return (
    <div className="contrib" role="table" aria-label="Review priority contributions">
      {(Object.keys(CONTRIB_LABEL) as (keyof Contrib)[]).map((k) => {
        const v = contrib[k] ?? 0
        return (
          <div className="contrib-row" role="row" key={k}>
            <span role="cell">{CONTRIB_LABEL[k]}</span>
            <span className="bar" role="presentation"><i className={v < 0 ? 'neg' : ''} style={{ width: `${Math.min(100, (Math.abs(v) / 0.3) * 100)}%` }} /></span>
            <span role="cell">{v >= 0 ? '+' : '−'}{Math.abs(v).toFixed(3)}</span>
          </div>
        )
      })}
      {priority !== undefined && (
        <div className="contrib-row" role="row" style={{ color: 'var(--text)', fontWeight: 600 }}>
          <span role="cell">Review priority</span><span /><span role="cell">{priority.toFixed(3)}</span>
        </div>
      )}
    </div>
  )
}

const ACTIONS: [string, string][] = [
  ['review_later', 'Review later'],
  ['likely_artefact', 'Likely artefact'],
  ['needs_field_check', 'Needs field check'],
]

export function Evidence({ obs, e, onReviewed }: { obs: Observation; e: EventDetail; onReviewed?: () => void }) {
  const [review, setReview] = useState<string | null>(e.review ?? null)
  const [toast, setToast] = useState<{ id: number; label: string; prev: string | null } | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const x = e.explanation

  const decide = async (action: string, label: string) => {
    setErr(null)
    try {
      const prev = review
      const r = await api.review(e.event_id, action)
      setReview(action)
      setToast({ id: r.id, label, prev })
      onReviewed?.()
      window.setTimeout(() => setToast((t) => (t && t.id === r.id ? null : t)), 6000)
    } catch (ex) {
      setErr(`Could not save the decision: ${(ex as Error).message}`)
    }
  }
  const undo = async () => {
    if (!toast) return
    await api.undo(toast.id)
    setReview(toast.prev)
    setToast(null)
    onReviewed?.()
  }

  return (
    <aside className="panel evidence enter" aria-label="Evidence">
      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
          <OutcomeTag outcome={e.outcome} />
          <span className="meta mono">{x.outcome_label}</span>
        </div>
        <p className="evidence-lead">{x.reason}</p>
      </div>

      <div className="metric-row" role="list">
        <div className="metric" role="listitem">
          <div className="v">{fmt(e.p_correct)}</div>
          <div className="l">{e.outcome === 'known' ? 'P(label correct)' : 'P(best library label)'}</div>
          <div className="k">{e.outcome === 'known' ? 'calibrated probability' : `calibrated · ${e.common_name || e.species_pred}`}</div>
        </div>
        <div className="metric" role="listitem">
          <div className="v">{fmt(e.sim_top)}</div>
          <div className="l">Nearest similarity</div>
          <div className="k">cosine, not a probability</div>
        </div>
        <div className="metric" role="listitem">
          <div className="v">{fmt(e.p_bio)}</div>
          <div className="l">Biological evidence</div>
          <div className="k">calibrated vs noise</div>
        </div>
        <div className="metric" role="listitem">
          <div className="v">{fmt(e.novelty_pct)}</div>
          <div className="l">Novelty percentile</div>
          <div className="k">vs library spread</div>
        </div>
        <div className="metric" role="listitem">
          <div className="v">{fmt(e.snr_db, 1)}<span style={{ fontSize: 13, color: 'var(--muted)' }}> dB</span></div>
          <div className="l">Signal above floor</div>
          <div className="k">{fmtHz(e.f_low)}–{fmtHz(e.f_high)}</div>
        </div>
        <div className="metric" role="listitem">
          <div className="v">{fmt(e.priority)}</div>
          <div className="l">Review priority</div>
          <div className="k">triage score, not P(discovery)</div>
        </div>
      </div>

      <section>
        <h3>Nearest library species</h3>
        <ul className="alts">
          {e.alternatives.map((a) => (
            <li key={a.species}>
              <span>{a.common_name || a.species} <span className="faint" style={{ fontStyle: 'italic' }}>{a.species}</span></span>
              <span className="mono">{fmt(a.similarity)}</span>
            </li>
          ))}
        </ul>
        <p className="meta" style={{ marginTop: 6 }}>Cosine similarity to each species' closest library clip (BirdNET embedding).</p>
      </section>

      <section><h3>Evidence for</h3><ul>{x.evidence_for.map((t) => <li key={t}>{t}</li>)}</ul></section>
      <section><h3>Evidence against</h3><ul>{x.evidence_against.length ? x.evidence_against.map((t) => <li key={t}>{t}</li>) : <li className="muted">None recorded.</li>}</ul></section>
      <section><h3>What would change our mind</h3><ul>{x.resolve.map((t) => <li key={t}>{t}</li>)}</ul></section>

      <section>
        <h3>Investigation decision</h3>
        <div className="decision-bar">
          {ACTIONS.map(([k, label]) => (
            <button key={k} className="btn small" aria-pressed={review === k} onClick={() => decide(k, label)}>{label}</button>
          ))}
        </div>
        <p className="meta" style={{ marginTop: 8 }}>Saved locally as a reviewer annotation. It never becomes training truth.</p>
        {err && <p role="alert" style={{ color: 'var(--error)', fontSize: 13 }}>{err}</p>}
      </section>

      <section>
        <h3>Why it ranks here</h3>
        <Contributions contrib={e.contrib} priority={e.priority} />
      </section>

      {obs.photos.length > 0 && (
        <section>
          <h3>Linked photo · same observation</h3>
          {obs.photos.slice(0, 1).map((p) => (
            <figure className="photo" key={p.media_id} style={{ margin: 0 }}>
              <img src={p.url} alt={`Photo attached to the same iNaturalist observation (${p.media_id})`} loading="lazy" />
              <figcaption>{p.attribution} · {p.license}{p.analysis ? '' : ' · image not analysed'}</figcaption>
            </figure>
          ))}
          <PhotoEvidence e={e} a={obs.photos[0]?.analysis ?? null} />
        </section>
      )}

      <section>
        <h3>Source and provenance</h3>
        <dl className="kv">
          <dt>Recording</dt><dd><a href={obs.media.source_url} target="_blank" rel="noreferrer">original file</a></dd>
          {obs.media.observation_url && (<><dt>Observation</dt><dd><a href={obs.media.observation_url} target="_blank" rel="noreferrer">iNaturalist</a></dd></>)}
          <dt>Licence</dt><dd>{obs.media.license}</dd>
          <dt>Recordist</dt><dd>{obs.media.recordist}</dd>
          <dt>Time (IST)</dt><dd>{obs.media.datetime_local?.slice(0, 16).replace('T', ' ') ?? 'not recorded'}</dd>
          <dt>Site cell</dt><dd>{obs.media.site_id ?? '—'}</dd>
          <dt>Split role</dt><dd>{obs.media.role}</dd>
          <dt>Source label</dt><dd>{e.truth.label ? `${e.truth.common_name || e.truth.label}` : '—'}</dd>
          <dt>Label status</dt><dd>{e.truth.pool === 'library' ? 'library species' : e.truth.pool === 'heldout' ? 'held out (simulated unknown)' : e.truth.pool === 'rare' ? 'outside library (rare)' : e.truth.pool}</dd>
          <dt>Closed-set baseline</dt><dd>{e.baselines.closed_set}</dd>
          <dt>Low-confidence baseline</dt><dd>{e.baselines.msp}</dd>
        </dl>
        <p className="meta" style={{ marginTop: 8 }}>Source labels are iNaturalist community identifications, shown for evaluation only and never used to decide this outcome.</p>
        {obs.issues.length > 0 && <ul style={{ marginTop: 8 }}>{obs.issues.map((i) => <li className="issue" key={i}>{i}</li>)}</ul>}
        <details className="prov" style={{ marginTop: 10 }}>
          <summary>Processing history</summary>
          <ol style={{ margin: 0, paddingLeft: 18 }}>{obs.processing.map((p) => <li key={p.step} className="meta"><strong style={{ color: 'var(--text)', fontWeight: 500 }}>{p.step}</strong> — {p.detail}</li>)}</ol>
        </details>
        <div style={{ display: 'flex', gap: 8, marginTop: 12, flexWrap: 'wrap' }}>
          <a className="btn small" href={`/api/export/${obs.media.media_id}.json`} download>Export JSON</a>
          <a className="btn small" href={`/api/export/${obs.media.media_id}.html`} target="_blank" rel="noreferrer">Printable report</a>
        </div>
      </section>

      {toast && (
        <div className="toast" role="status">
          Marked “{toast.label}”.
          <button className="btn small" onClick={undo}>Undo</button>
        </div>
      )}
    </aside>
  )
}

function PhotoEvidence({ e, a }: { e: EventDetail; a: ImageAnalysis | null }) {
  if (!a || a.status !== 'ok') return null
  const f = e.fusion
  const name = (t: { common_name: string; species: string }) => t.common_name || t.species
  const sharp = a.quality ? a.quality.sharpness : null
  return (
    <div className="photo-evidence">
      {f && e.outcome !== 'unfamiliar' && (
        <p className={`fuse ${f.conflict ? 'conflict' : f.agree ? 'agree' : ''}`}>
          {f.conflict ? <><strong>Sound and photo disagree.</strong> The call points to {name(f.audio)}, the photo to {name(f.photo)}. Canopy shows both rather than averaging the conflict away.</>
            : f.agree ? <><strong>Sound and photo agree</strong> on {name(f.audio)}.</>
              : <><strong>Weak photo evidence.</strong> Photo leans to {name(f.photo)} ({f.photo.share.toFixed(2)}); sound to {name(f.audio)}.</>}
          <span className="meta"> Fused (photo weight {f.photo_weight}, {f.weight_source}): {name(f.fused)}. {f.note}</span>
        </p>
      )}
      {e.outcome !== 'known' && a.regional_top && (
        <div>
          <div className="meta" style={{ marginBottom: 6 }}>BioCLIP 2 on the photo, over the regional checklist — a lead for the reviewer, not a label:</div>
          <ol className="leads">
            {a.regional_top.slice(0, 3).map((t) => (
              <li key={t.species}><span>{name(t)}</span> <span className="mono faint">{t.p.toFixed(2)}</span>{!t.in_library && <span className="tag o-ambiguous" style={{ marginLeft: 6 }}>not in library</span>}</li>
            ))}
          </ol>
        </div>
      )}
      {sharp !== null && sharp < 60 && <p className="meta">Photo is soft (edge variance {sharp.toFixed(0)}); treat it as weak evidence.</p>}
    </div>
  )
}
