import { useEffect, useSyncExternalStore } from 'react'

/** One shared audio element: starting any clip stops the previous one (A/B never overlaps). */
type State = { src: string | null; key: string | null; time: number; playing: boolean; duration: number; stopAt: number | null }

const el = typeof Audio !== 'undefined' ? new Audio() : (null as unknown as HTMLAudioElement)
if (el) el.preload = 'auto'
let state: State = { src: null, key: null, time: 0, playing: false, duration: 0, stopAt: null }
const subs = new Set<() => void>()
let raf = 0

function emit(patch: Partial<State>) {
  state = { ...state, ...patch }
  subs.forEach((f) => f())
}

function tick() {
  if (!el) return
  const t = el.currentTime
  if (state.stopAt !== null && t >= state.stopAt) {
    el.pause()
    emit({ time: state.stopAt, playing: false, stopAt: null })
    return
  }
  emit({ time: t })
  if (!el.paused && document.visibilityState === 'visible') raf = requestAnimationFrame(tick)
}

if (el) {
  el.addEventListener('play', () => { emit({ playing: true }); cancelAnimationFrame(raf); raf = requestAnimationFrame(tick) })
  el.addEventListener('pause', () => { cancelAnimationFrame(raf); emit({ playing: false, time: el.currentTime }) })
  el.addEventListener('ended', () => emit({ playing: false }))
  el.addEventListener('loadedmetadata', () => emit({ duration: el.duration }))
  el.addEventListener('seeked', () => emit({ time: el.currentTime }))
  document.addEventListener('visibilitychange', () => {
    // stop costly rendering while hidden; audio itself keeps playing
    cancelAnimationFrame(raf)
    if (document.visibilityState === 'visible' && !el.paused) raf = requestAnimationFrame(tick)
  })
}

export const audio = {
  get: () => state,
  subscribe(f: () => void) { subs.add(f); return () => { subs.delete(f) } },
  async play(src: string, key: string, from?: number, to?: number) {
    if (!el) return
    if (state.src !== src) {
      el.pause()
      el.src = src
      emit({ src, key, time: from ?? 0, duration: 0 })
      await new Promise<void>((res) => {
        const done = () => { el.removeEventListener('loadedmetadata', done); res() }
        el.addEventListener('loadedmetadata', done)
        el.load()
      })
    } else if (state.key !== key) {
      emit({ key })
    }
    if (from !== undefined) el.currentTime = from
    emit({ stopAt: to ?? null })
    try { await el.play() } catch { emit({ playing: false }) }
  },
  pause() { el?.pause() },
  toggle(src: string, key: string) {
    if (state.src === src && state.key === key && state.playing) { el.pause(); return }
    void audio.play(src, key, state.src === src && state.key === key ? el.currentTime : undefined)
  },
  seek(src: string, key: string, t: number) {
    if (state.src !== src || state.key !== key) { void audio.play(src, key, t).then(() => el.pause()); return }
    el.currentTime = t
    emit({ time: t })
  },
  stop() { if (el) { el.pause() } emit({ stopAt: null }) },
}

export function useAudio() {
  return useSyncExternalStore(audio.subscribe, audio.get)
}

export function useStopOnUnmount() {
  useEffect(() => () => audio.stop(), [])
}
