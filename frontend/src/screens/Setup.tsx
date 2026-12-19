import { useEffect, useState } from 'react'
import { Mark } from '../components/Mark'

// Where the published study pack will live. Set at build time; empty until a release exists.
const PACK_URL = (import.meta.env.VITE_PACK_URL as string | undefined) ?? ''

interface PackStatus { state: string; detail?: string; progress?: number | null; error?: string | null; study: boolean }
declare global { interface Window { canopy?: { choosePack: () => Promise<string | null>; version?: string } } }

export function Setup({ onReady }: { onReady: () => void }) {
  const [st, setSt] = useState<PackStatus | null>(null)
  const [url, setUrl] = useState(PACK_URL)
  const [path, setPath] = useState('')
  const [err, setErr] = useState<string | null>(null)
  const busy = st?.state === 'downloading' || st?.state === 'installing'

  useEffect(() => {
    if (!busy) return
    const t = setInterval(async () => {
      const s: PackStatus = await (await fetch('/api/pack/status')).json()
      setSt(s)
      if (s.study && s.state === 'installed') { clearInterval(t); onReady() }
    }, 700)
    return () => clearInterval(t)
  }, [busy, onReady])

  const start = async (body: { path?: string; url?: string }) => {
    setErr(null)
    const r = await fetch('/api/pack/install', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    if (!r.ok) { setErr((await r.json()).detail ?? `${r.status}`); return }
    setSt({ state: body.url ? 'downloading' : 'installing', detail: 'Starting', study: false })
  }
  const choose = async () => {
    if (window.canopy?.choosePack) { const p = await window.canopy.choosePack(); if (p) { setPath(p); void start({ path: p }) } }
  }

  return (
    <main className="page setup" id="main">
      <div className="setup-card panel enter">
        <div className="brand" style={{ fontSize: 20 }}><Mark /> Canopy</div>
        <h1 className="h-section" style={{ marginTop: 18 }}>Open a study</h1>
        <p className="lede">Canopy works on an analysed study. Install the Western Ghats study pack (about 1.2 GB: 3,318 analysed recordings, 537 photos, 232 camera-trap frames, every result in this app) from a file or the web. Everything stays on this computer.</p>

        <section className="setup-opt">
          <h2 className="h-card">From a file</h2>
          {window.canopy?.choosePack
            ? <button className="btn amber" onClick={choose} disabled={busy}>Choose study pack…</button>
            : <form onSubmit={(e) => { e.preventDefault(); if (path.trim()) void start({ path: path.trim() }) }} className="setup-row">
                <input aria-label="Path to the study pack zip" value={path} onChange={(e) => setPath(e.target.value)} placeholder="/path/to/canopy-study-pack.zip" />
                <button className="btn amber" type="submit" disabled={busy || !path.trim()}>Install</button>
              </form>}
        </section>

        <section className="setup-opt">
          <h2 className="h-card">From the web</h2>
          <form onSubmit={(e) => { e.preventDefault(); if (url.trim()) void start({ url: url.trim() }) }} className="setup-row">
            <input aria-label="Study pack address" value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://…/canopy-study-pack.zip" />
            <button className="btn" type="submit" disabled={busy || !url.trim()}>Download and install</button>
          </form>
        </section>

        {st && st.state !== 'idle' && (
          <div className="setup-progress" aria-live="polite">
            <div className="track"><i style={{ width: `${Math.round((st.progress ?? 0) * 100)}%` }} className={st.progress == null ? 'indet' : undefined} /></div>
            <div className="meta">{st.state === 'error' ? '' : st.detail}</div>
          </div>
        )}
        {(err || st?.error) && <p role="alert" style={{ color: 'var(--error)', margin: 0 }}>{err || st?.error}</p>}
        <p className="meta">Importing and scoring new recordings needs the analysis models as well (2.4 GB), which this install does not include. Browsing, listening, challenging findings, reviews, trends, camera traps and scientific briefs all work without them.</p>
      </div>
    </main>
  )
}
