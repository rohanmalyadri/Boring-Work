import { useSyncExternalStore } from 'react'

const subs = new Set<() => void>()
window.addEventListener('popstate', () => subs.forEach((f) => f()))

export function navigate(to: string, opts: { replace?: boolean; transition?: boolean } = {}) {
  const go = () => {
    if (opts.replace) history.replaceState(null, '', to)
    else history.pushState(null, '', to)
    subs.forEach((f) => f())
  }
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const d = document as Document & { startViewTransition?: (cb: () => void) => unknown }
  if (opts.transition && d.startViewTransition && !reduce) d.startViewTransition(go)
  else go()
}

export function useLocation() {
  return useSyncExternalStore(
    (f) => { subs.add(f); return () => { subs.delete(f) } },
    () => location.pathname + location.search,
  )
}

export function param(name: string): string | null {
  return new URLSearchParams(location.search).get(name)
}
