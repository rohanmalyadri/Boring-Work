import { useEffect, useState } from 'react'
import { api } from '../api'
import type { Brief, BriefConfig } from '../api'

/** Wrap numbers and names the grounding check could not trace, so a reader sees them at once. */
function Marked({ text, bad }: { text: string; bad: string[] }) {
  if (!bad.length) return <>{text}</>
  const esc = bad.map((b) => b.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).sort((a, b) => b.length - a.length)
  const re = new RegExp(`(${esc.join('|')})`, 'g')
  return <>{text.split(re).map((part, i) => (bad.includes(part) ? <mark key={i} className="ungrounded" title="Not found in the evidence">{part}</mark> : part))}</>
}

export function BriefPanel({ cid }: { cid: number }) {
  const [cfg, setCfg] = useState<BriefConfig | null>(null)
  const [key, setKey] = useState('')
  const [res, setRes] = useState<Brief | null>(null)
  const [ev, setEv] = useState<Record<string, unknown> | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { api.briefConfig().then(setCfg).catch(() => setCfg(null)) }, [])
  useEffect(() => { setRes(null); setEv(null); setErr(null) }, [cid])

  const draft = async (refresh = false) => {
    setBusy(true); setErr(null)
    try { setRes(await api.brief(cid, refresh)) } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  const saveKey = async () => {
    setErr(null)
    try { setCfg(await api.setBriefConfig({ api_key: key })); setKey('') } catch (e) { setErr((e as Error).message) }
  }
  const g = res?.grounding
  const bad = g ? [...g.ungrounded_numbers, ...g.ungrounded_names] : []
  const b = res?.brief

  return (
    <section className="brief panel" aria-label="Scientific brief">
      <div>
        <span className="eyebrow">Scientific brief · Adaption Labs</span>
        <h3 className="h-card" style={{ marginTop: 4 }}>What would a careful biologist make of this?</h3>
        <p className="meta" style={{ margin: '4px 0 0' }}>
          A hosted language model drafts hypotheses from Canopy's measurements of this pattern. It sends derived numbers and species names only, never audio, locations or recordist names, and only when you ask. Every number and species in the reply is checked against what was sent.
        </p>
      </div>

      {cfg && !cfg.configured && (
        <form className="brief-key" onSubmit={(e) => { e.preventDefault(); if (key.trim()) void saveKey() }}>
          <label className="meta" htmlFor="adaption-key">Adaption Labs API key, stored on this computer only</label>
          <div style={{ display: 'flex', gap: 8 }}>
            <input id="adaption-key" type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value)} placeholder="Paste key" />
            <button className="btn small" type="submit" disabled={!key.trim()}>Save</button>
          </div>
        </form>
      )}

      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        <button className="btn" onClick={() => draft(false)} disabled={busy || !cfg?.configured}>{busy ? 'Drafting and checking…' : res ? 'Draft again from cache' : 'Draft brief'}</button>
        {res?.status === 'drafted' && <button className="btn small" onClick={() => draft(true)} disabled={busy}>New draft</button>}
        <button className="btn small" onClick={() => (ev ? setEv(null) : api.briefEvidence(cid).then(setEv).catch((e) => setErr(e.message)))} aria-expanded={!!ev}>
          {ev ? 'Hide' : 'See'} exactly what is sent
        </button>
      </div>
      {ev && <pre className="brief-ev mono">{JSON.stringify(ev, null, 1)}</pre>}
      {err && <p role="alert" style={{ color: 'var(--error)', margin: 0 }}>{err}</p>}
      {res?.status === 'not_configured' && <p className="meta">{res.reason}</p>}

      {b && g && (
        <div className="brief-out enter" aria-live="polite">
          <div className={`ground ${g.verdict}`}>
            {g.verdict === 'grounded'
              ? <>All {g.numbers} numbers and every species named trace to the evidence.</>
              : <>{g.ungrounded_numbers.length ? `${g.ungrounded_numbers.length} number${g.ungrounded_numbers.length === 1 ? '' : 's'}` : ''}{g.ungrounded_numbers.length && g.ungrounded_names.length ? ' and ' : ''}{g.ungrounded_names.length ? `${g.ungrounded_names.length} name${g.ungrounded_names.length === 1 ? '' : 's'}` : ''} not found in the evidence, marked below. Treat them as unsupported.</>}
            {res.attempts && res.attempts.length > 1 && <span className="faint"> The first draft failed the check and was corrected once.</span>}
          </div>
          <p className="brief-head"><Marked text={b.headline} bad={bad} /></p>
          {b.observations.length > 0 && <><h4 className="h-sub">Observed</h4><ul>{b.observations.map((o, i) => <li key={i}><Marked text={o} bad={bad} /></li>)}</ul></>}
          {b.hypotheses.length > 0 && <>
            <h4 className="h-sub">Hypotheses</h4>
            <ol className="hyp">
              {b.hypotheses.map((h, i) => (
                <li key={i}>
                  <strong><Marked text={h.claim} bad={bad} /></strong>
                  <dl>
                    <dt>For</dt><dd><Marked text={h.support} bad={bad} /></dd>
                    <dt>Against</dt><dd><Marked text={h.against} bad={bad} /></dd>
                    <dt>Test</dt><dd><Marked text={h.test} bad={bad} /></dd>
                  </dl>
                </li>
              ))}
            </ol>
          </>}
          {b.caveats.length > 0 && <><h4 className="h-sub">Caveats</h4><ul>{b.caveats.map((o, i) => <li key={i}><Marked text={o} bad={bad} /></li>)}</ul></>}
          {b.next_steps.length > 0 && <><h4 className="h-sub">Next steps</h4><ul>{b.next_steps.map((o, i) => <li key={i}><Marked text={o} bad={bad} /></li>)}</ul></>}
          <p className="meta mono">{res.provider} · {res.model} · {res.cached ? 'cached' : `${((res.latency_ms ?? 0) / 1000).toFixed(1)} s`} · machine-drafted from Canopy's measurements; verify before citing</p>
        </div>
      )}
    </section>
  )
}
