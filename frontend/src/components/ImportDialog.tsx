import { useEffect, useRef, useState } from 'react'
import { api } from '../api'

type Audit = Awaited<ReturnType<typeof api.importFiles>>

export function ImportDialog({ onClose }: { onClose: () => void }) {
  const [over, setOver] = useState(false)
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState<Audit | null>(null)
  const [status, setStatus] = useState<Awaited<ReturnType<typeof api.importStatus>> | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const dlg = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null
    dlg.current?.focus()
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', k)
    return () => { window.removeEventListener('keydown', k); prev?.focus() }
  }, [onClose])

  useEffect(() => {
    if (!res || status?.state === 'done') return
    const t = window.setInterval(() => api.importStatus(res.job).then(setStatus).catch(() => undefined), 1200)
    return () => window.clearInterval(t)
  }, [res, status?.state])

  const send = async (files: File[]) => {
    if (!files.length) return
    setBusy(true); setErr(null)
    try { setRes(await api.importFiles(files)) } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }

  return (
    <div className="modal-back" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="imp-title" tabIndex={-1} ref={dlg}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'start', gap: 12 }}>
          <div>
            <span className="eyebrow">Import observations</span>
            <h2 id="imp-title" className="h-section" style={{ fontSize: 26, marginTop: 4 }}>Add recordings or a folder</h2>
          </div>
          <button className="btn small" onClick={onClose}>Close</button>
        </div>
        {!res && (
          <div
            className={`dropzone${over ? ' over' : ''}`}
            style={{ marginTop: 18 }}
            onDragOver={(e) => { e.preventDefault(); setOver(true) }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); void send([...e.dataTransfer.files]) }}
          >
            <p style={{ margin: 0 }}>Drop audio, images and metadata here</p>
            <p className="meta" style={{ margin: 0 }}>Audio: WAV · MP3 · FLAC · OGG · M4A. Images: JPEG · PNG · WebP. Tables: CSV · JSON. Up to 500 files per import; 200 MB per audio file.</p>
            <div style={{ display: 'flex', gap: 8 }}>
              <button className="btn primary" disabled={busy} onClick={() => inputRef.current?.click()}>{busy ? 'Checking files…' : 'Choose files'}</button>
            </div>
            <input ref={inputRef} type="file" multiple hidden onChange={(e) => void send([...(e.target.files ?? [])])} />
            {err && <p role="alert" style={{ color: 'var(--error)' }}>{err}</p>}
          </div>
        )}
        {res && (
          <div style={{ marginTop: 18, display: 'flex', flexDirection: 'column', gap: 14 }} aria-live="polite">
            <div className="metric-row">
              <div className="metric"><div className="v">{res.audit.by_status.usable ?? 0}</div><div className="l">Usable</div></div>
              <div className="metric"><div className="v">{(res.audit.by_status.skipped ?? 0) + (res.audit.by_status.duplicate ?? 0)}</div><div className="l">Skipped or duplicate</div></div>
              <div className="metric"><div className="v" style={{ color: res.audit.by_status.error ? 'var(--error)' : undefined }}>{res.audit.by_status.error ?? 0}</div><div className="l">Import errors</div></div>
            </div>
            <table className="audit-table">
              <thead><tr><th>File</th><th>Status</th><th>Reason</th></tr></thead>
              <tbody>{res.audit.rows.map((r) => <tr key={r.path}><td className="mono">{r.path}</td><td style={{ color: r.status === 'error' ? 'var(--error)' : r.status === 'usable' ? 'var(--fern)' : 'var(--muted)' }}>{r.status}</td><td className="muted">{r.reason || (r.modality === 'audio' ? 'queued for processing' : '—')}</td></tr>)}</tbody>
            </table>
            <div className="meta">Processing: {status?.state ?? res.state}{status?.processed?.length ? ` · ${status.processed.filter((p) => p.state === 'processed').length} processed` : ''}</div>
            {status?.processed?.map((p) => <div key={p.file} className="meta mono">{p.file}: {p.state}{p.events !== undefined ? ` · ${p.events} event(s) detected` : ''}{p.reason ? ` · ${p.reason}` : ''}</div>)}
            <p className="meta">Imported recordings are audited and processed into events here. They join the ranked study after the next <span className="mono">canopy build</span>, which recalibrates nothing: thresholds stay frozen.</p>
          </div>
        )}
      </div>
    </div>
  )
}
