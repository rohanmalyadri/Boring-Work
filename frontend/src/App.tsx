import { useEffect, useState } from 'react'
import type { Study } from './api'
import { api } from './api'
import { ImportDialog } from './components/ImportDialog'
import { Mark } from './components/Mark'
import { useLocation, navigate } from './lib/router'
import { Atlas } from './screens/Atlas'
import { CameraTraps } from './screens/CameraTraps'
import { Ecology } from './screens/Ecology'
import { FieldDesk } from './screens/FieldDesk'
import { Setup } from './screens/Setup'
import { Validation } from './screens/Validation'

export default function App() {
  const loc = useLocation()
  const [study, setStudy] = useState<Study | null>(null)
  const [importing, setImporting] = useState(false)
  const [hasStudy, setHasStudy] = useState<boolean | null>(null)
  const [gen, setGen] = useState(0)
  useEffect(() => {
    fetch('/api/health').then((r) => r.json()).then((h) => {
      setHasStudy(h.study !== false)
      if (h.study !== false) api.study().then(setStudy).catch(() => setStudy(null))
    }).catch(() => setHasStudy(true))
  }, [gen])

  const url = new URL(loc, location.origin)
  const path = url.pathname
  const q = url.searchParams
  let screen: React.ReactNode
  let current = 'desk'
  if (path.startsWith('/observation/')) {
    screen = <FieldDesk study={study} mode="inspect" obsId={decodeURIComponent(path.split('/')[2])} eventId={q.get('e')} onImport={() => setImporting(true)} />
  } else if (path.startsWith('/atlas')) {
    current = 'atlas'
    screen = <Atlas clusterParam={q.get('c') !== null ? Number(q.get('c')) : null} focusParam={q.get('focus')} />
  } else if (path.startsWith('/ecology')) {
    current = 'ecology'
    screen = <Ecology />
  } else if (path.startsWith('/camera-traps')) {
    current = 'camera'
    screen = <CameraTraps />
  } else if (path.startsWith('/validation')) {
    current = 'validation'
    screen = <Validation />
  } else {
    screen = <FieldDesk study={study} mode="desk" obsId={q.get('obs')} eventId={q.get('e')} onImport={() => setImporting(true)} />
  }
  useEffect(() => { window.scrollTo({ top: 0 }) }, [path])
  if (hasStudy === null) return null
  if (!hasStudy) return <Setup onReady={() => setGen((g) => g + 1)} />

  const link = (to: string, id: string, label: string) => (
    <a href={to} aria-current={current === id ? 'page' : undefined} onClick={(e) => {
      e.preventDefault()
      if (id === 'desk') {
        const s = sessionStorage.getItem('canopy.selection')
        const f = sessionStorage.getItem('canopy.filter')
        const p = new URLSearchParams()
        if (f) p.set('f', f)
        if (s) { const j = JSON.parse(s); p.set('obs', j.obs); p.set('e', j.e) }
        navigate(`/?${p}`, { transition: true })
      } else navigate(to, { transition: true })
    }}>{label}</a>
  )

  return (
    <>
      <a href="#main" className="sr-only">Skip to content</a>
      <header className="topbar">
        <a className="brand" href="/" onClick={(e) => { e.preventDefault(); navigate('/', { transition: true }) }} aria-label="Canopy home">
          <Mark /> Canopy
        </a>
        <nav className="nav" aria-label="Primary">
          {link('/', 'desk', 'Field desk')}
          {link('/atlas', 'atlas', 'Atlas')}
          {link('/camera-traps', 'camera', 'Camera traps')}
          {link('/ecology', 'ecology', 'Trends')}
          {link('/validation', 'validation', 'Validation')}
        </nav>
        <span className="spacer" />
        {study && <span className="study-chip mono">{study.counts.recordings.toLocaleString()} recordings · {study.counts.library_species} library species</span>}
        <button className="btn" onClick={() => setImporting(true)} aria-label="Import observations">
          <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M7 1.5v8M3.5 6 7 9.5 10.5 6M2 12.5h10" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" /></svg>
          <span className="btn-import-label">Import observations</span>
        </button>
      </header>
      {screen}
      {importing && <ImportDialog onClose={() => setImporting(false)} />}
    </>
  )
}
