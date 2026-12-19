export function Mark({ size = 22 }: { size?: number }) {
  // A canopy arc crossed by the listening cursor.
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="9" fill="#141C19" />
      <path d="M6.5 21c3-7.2 6.6-10.4 9.5-10.4S22.5 13.8 25.5 21" fill="none" stroke="#A7D9AD" strokeWidth="2.2" strokeLinecap="round" />
      <path d="M6.5 25.5h19" stroke="rgba(167,217,173,0.35)" strokeWidth="1.4" strokeLinecap="round" />
      <path d="M16 6.5v19" stroke="#F4BB72" strokeWidth="2.2" strokeLinecap="round" />
    </svg>
  )
}

export function OutcomeTag({ outcome, active = false }: { outcome: string; active?: boolean }) {
  const meta: Record<string, [string, string]> = {
    known: ['●', 'Known species'],
    unfamiliar: ['◆', 'Potentially unfamiliar'],
    noise: ['×', 'Environmental noise'],
    ambiguous: ['○', 'Ambiguous'],
    reference: ['·', 'Library reference'],
  }
  const [sym, label] = meta[outcome] ?? ['•', outcome]
  return (
    <span className={`tag o-${outcome}${active ? ' active' : ''}`}>
      <span className="sym" aria-hidden="true">{sym}</span>
      {label}
    </span>
  )
}
