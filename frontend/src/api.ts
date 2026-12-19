export type Outcome = 'known' | 'unfamiliar' | 'noise' | 'ambiguous'

export interface Explanation {
  headline: string
  outcome_label: string
  reason: string
  evidence_for: string[]
  evidence_against: string[]
  resolve: string[]
}

export interface Contrib {
  biological_evidence: number
  novelty: number
  independent_recurrence: number
  quality: number
  corroboration: number
  artefact_penalty: number
}

export interface EventSummary {
  event_id: string
  row: number
  media_id: string
  rank: number | null
  priority: number
  contrib: Contrib
  outcome: Outcome
  species_pred: string
  common_name: string
  p_correct: number
  p_bio: number
  novelty_pct: number
  sim_top: number
  t0: number
  t1: number
  f_low: number | null
  f_high: number | null
  snr_db: number
  date: string | null
  hour: string | number | null
  site_id: string | null
  recordist: string
  dataset: string
  cluster: number | null
  cluster_recordings: number | null
  cluster_recordists: number | null
  role: string
  has_photo: boolean
  explanation?: Explanation
  review?: string | null
  position?: number
  pattern_more?: number
  nearest?: { species: string; common_name: string; similarity: number; scope?: 'pattern' | 'event' } | null
}

export interface SpectrogramMeta {
  url: string
  width: number
  height: number
  px_per_s: number
  fmin_hz: number
  fmax_hz: number
  ticks: { hz: number; frac: number }[]
  vmin_db: number
  vmax_db: number
}

export interface Reference {
  event_id: string
  media_id: string
  species: string
  common_name: string
  similarity: number
  t0: number
  t1: number
  f_low: number | null
  f_high: number | null
  audio_url: string
  spectrogram: SpectrogramMeta
  duration: number
  recordist: string
  license: string
  attribution: string
  source_url: string
}

export interface EventDetail extends EventSummary {
  explanation: Explanation
  alternatives: { species: string; common_name: string; similarity: number }[]
  nearest_references: Reference[]
  geo_plausibility: number | null
  geo_expected_outside_library: { species: string; common_name: string; score: number }[]
  quality: { snr_db: number; flatness: number; low_ratio: number; clip_frac: number; background_only: boolean }
  truth: { category: string; label: string | null; pool: string; common_name: string }
  baselines: { closed_set: string; msp: string }
  fusion?: Fusion | null
}

export interface Taxon { species: string; common_name: string }
export interface ImageAnalysis {
  kind?: string
  status?: string
  quality?: { sharpness: number; brightness: number; contrast: number; saturation: number; width: number; height: number }
  library_top?: (Taxon & { p: number })[]
  regional_top?: (Taxon & { p: number; in_library: boolean })[]
  model?: string
}
export interface Fusion {
  audio: Taxon & { share: number }
  photo: Taxon & { share: number }
  fused: Taxon & { share: number }
  agree: boolean
  conflict: boolean
  photo_weight: number
  weight_source: string
  note: string
}

export interface Observation {
  media: {
    media_id: string
    dataset: string
    audio_url: string
    source_url: string
    observation_url: string | null
    license: string
    attribution: string
    date: string | null
    datetime_local: string | null
    site_id: string | null
    lat_coarse: number | null
    lon_coarse: number | null
    recordist: string
    observation_group: string
    role: string
  }
  duration_analysed_s: number
  spectrogram: SpectrogramMeta
  activity: { t0: number; t1: number; bio: number; snr_db: number }[]
  events: EventDetail[]
  photos: { media_id: string; url: string; license: string; attribution: string; source_url: string; analysis: ImageAnalysis | null }[]
  issues: string[]
  processing: { step: string; detail: string }[]
}

export interface Study {
  name: string
  region: string
  counts: Record<string, number>
  outcomes_review: Partial<Record<Outcome, number>>
  outcomes_review_recordings?: Partial<Record<Outcome, number>>
  patterns?: { total: number; recurring_across_recordists: number; discovery_space: string }
  imports?: number
  thresholds: Record<string, string | number>
  build: Record<string, unknown>
  provenance: { dataset: string; scope: string; licence: string; url: string; fetch: string }[]
  caveats: string[]
}

export interface AtlasPoint {
  row: number
  event_id: string
  media_id: string
  x: number
  y: number
  outcome: Outcome | 'reference'
  role: string
  species: string
  common_name: string
  cluster: number | null
  recordist: string
  site_id: string | null
  date: string | null
  dataset: string
  priority: number
}

export interface ClusterCard {
  cluster_id: number
  n_events: number
  n_recordings: number
  n_recordists: number
  recordists: string[]
  dominant_recordist_share: number
  n_sites: number
  n_observations: number
  cohesion: number
  background_cohesion: number
  medoid_event: string
  medoid_media: string
  nearest_library_species: { species: string; common_name: string; n: number }[]
  closest: { species: string; common_name: string; similarity: number } | null
  source_labels: { species: string; common_name: string; n: number }[]
  mean_priority: number
  top_priority?: number
  date_range: [string | null, string | null]
  quality_concerns: string[]
}

export interface ClusterDetail extends ClusterCard {
  members: EventSummary[]
  representatives: { event_id: string; media_id: string; t0: number; t1: number; f_low: number | null; f_high: number | null; spectrogram: SpectrogramMeta; recordist: string; date: string; site_id: string }[]
  nearest_references: Reference[]
  challenge_options: { recordists: { id: string; label: string; events: number }[]; collapse_repeats: boolean; mute_sources: string[] }
}

export interface ChallengeSide {
  priority: number
  contrib: Partial<Contrib>
  n_events: number
  n_recordings: number
  n_observations: number
  n_recordists: number
  dominant_recordist_share: number
  rank_among_clusters: number | null
  n_clusters: number
}

export interface ChallengeResult {
  cluster_id: number
  status: 'persists' | 'persists_weaker' | 'persists_single_source' | 'dissolves'
  jaccard_with_original: number
  before: ChallengeSide
  after: ChallengeSide | null
  removed: Record<string, number>
  changes: { what: string; before: number; after: number }[]
  why: string
  note: string
  latency_ms: number
  after_members: number[]
}

export interface TrendBin { bin: number; recordings: number; known_share: number | null; unfamiliar_share: number | null; noise_share: number | null }
export interface SpeciesRow { species: string; total: number; per100: (number | null)[]; counts: number[] }
export interface Trends {
  status: 'measured' | 'not_measured'
  reason?: string
  scope: string
  diel: TrendBin[]
  monthly: TrendBin[]
  species_diel: { bins: number[]; rows: SpeciesRow[] }
  species_monthly: { bins: number[]; rows: SpeciesRow[] }
  species_names: Record<string, string>
  cooccurrence: { a: string; b: string; a_name: string; b_name: string; together: number; a_total: number; b_total: number; pmi: number }[]
  cells: { site_id: string; lat: number | null; lon: number | null; recordings: number; richness: number; rarefied_richness: number | null; unfamiliar_share: number; noise_share: number; geo_missing: number | null }[]
  correlations: { x: string; y: string; rho: number | null; lo: number | null; hi: number | null; n: number; why: string; verdict: string }[]
  min_cell_recordings: number
  caveats: string[]
}

export interface CameraItem {
  media_id: string
  url: string
  sequence: string
  camera: string
  datetime: string | null
  hour: number | null
  decision: 'empty' | 'named' | 'animal_unnamed'
  label: string
  animal_conf: number
  species_top: { label: string; name: string; p: number }[]
  boxes: { cls: string; conf: number; xyxy_norm: [number, number, number, number] }[]
  crop_area_frac: number | null
  sharpness: number | null
  annotation: string | null
  attribution: string
  license: string
}
export interface CameraGallery {
  thresholds: { t_detection: number; t_name: number; fitted: boolean }
  counts: Partial<Record<CameraItem['decision'], number>>
  named_species: Record<string, number>
  animal_by_hour: Record<string, number>
  n_images: number
  n_sequences: number
  n_cameras: number
  note: string
  evaluation: { rows: { metric: string; value: number | null; n: number }[]; note: string } | null
  items: CameraItem[]
}

export interface BriefConfig { configured: boolean; key_source: string; model: string | null; host: string; prompt_version: string }
export interface Grounding { numbers: number; numbers_grounded: number; ungrounded_numbers: string[]; ungrounded_names: string[]; verdict: 'grounded' | 'not_grounded' }
export interface Brief {
  status: 'drafted' | 'not_configured'
  reason?: string
  model?: string
  provider?: string
  brief?: { headline: string; observations: string[]; hypotheses: { claim: string; support: string; against: string; test: string }[]; caveats: string[]; next_steps: string[] }
  grounding?: Grounding
  attempts?: { grounding: Grounding }[]
  evidence?: Record<string, unknown>
  latency_ms?: number
  cached?: boolean
}

async function j<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init)
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    try {
      const b = await r.json()
      if (b?.detail) msg = typeof b.detail === 'string' ? b.detail : JSON.stringify(b.detail)
    } catch {
      /* body was not JSON */
    }
    throw new Error(msg)
  }
  return r.json() as Promise<T>
}

export const api = {
  study: () => j<Study>('/api/study'),
  queue: (outcome = '', limit = 120, source = '') => j<{ items: EventSummary[]; total: number; counts?: Record<string, number> }>(`/api/queue?limit=${limit}&outcome=${outcome}&source=${source}`),
  observation: (id: string) => j<Observation>(`/api/observation/${encodeURIComponent(id)}`),
  atlas: () => j<{ points: AtlasPoint[]; clusters: ClusterCard[]; space: string; note: string }>('/api/atlas'),
  cluster: (id: number) => j<ClusterDetail>(`/api/cluster/${id}`),
  challenge: (id: number, body: { exclude_recordists: string[]; collapse_repeats: boolean; mute_sources: string[] }) =>
    j<ChallengeResult>(`/api/cluster/${id}/challenge`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  review: (event_id: string, action: string) =>
    j<{ id: number; event_id: string; action: string; note: string }>('/api/reviews', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ event_id, action }) }),
  undo: (id: number) => j<{ id: number; undone: boolean }>(`/api/reviews/${id}/undo`, { method: 'POST' }),
  trends: () => j<Trends>('/api/trends'),
  cameraTraps: () => j<CameraGallery>('/api/camera-traps'),
  briefConfig: () => j<BriefConfig>('/api/brief/config'),
  setBriefConfig: (body: { api_key?: string; model?: string }) => j<BriefConfig>('/api/brief/config', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  briefEvidence: (cid: number) => j<Record<string, unknown>>(`/api/brief/evidence/pattern/${cid}`),
  brief: (cid: number, refresh = false) => j<Brief>(`/api/brief/pattern/${cid}${refresh ? '?refresh=true' : ''}`, { method: 'POST' }),
  validation: () => j<Record<string, unknown>>('/api/validation'),
  audit: () => j<Record<string, unknown>>('/api/audit'),
  importFiles: (files: File[]) => {
    const fd = new FormData()
    files.forEach((f) => fd.append('files', f, f.name))
    return j<{ job: string; state: string; audit: { files: number; by_status: Record<string, number>; reasons: Record<string, number>; rows: { path: string; status: string; reason: string; modality: string }[] }; processed: unknown[] }>('/api/import', { method: 'POST', body: fd })
  },
  importStatus: (job: string) => j<{ job: string; state: string; processed: { file: string; state: string; events?: number; reason?: string; media_id?: string }[] }>(`/api/import/${job}`),
}

export const OUTCOME_META: Record<Outcome | 'reference', { label: string; short: string; symbol: string; cls: string }> = {
  known: { label: 'Known species', short: 'Known', symbol: '●', cls: 'o-known' },
  unfamiliar: { label: 'Potentially unfamiliar', short: 'Unfamiliar', symbol: '◆', cls: 'o-unfamiliar' },
  noise: { label: 'Environmental noise', short: 'Noise', symbol: '×', cls: 'o-noise' },
  ambiguous: { label: 'Ambiguous', short: 'Ambiguous', symbol: '○', cls: 'o-ambiguous' },
  reference: { label: 'Library reference', short: 'Reference', symbol: '·', cls: 'o-reference' },
}

export const fmt = (x: number | null | undefined, n = 2) => (x === null || x === undefined || Number.isNaN(x) ? '—' : x.toFixed(n))
export const fmtTime = (s: number) => {
  const m = Math.floor(s / 60)
  const r = s - m * 60
  return `${m}:${r.toFixed(2).padStart(5, '0')}`
}
export const fmtHz = (hz: number | null | undefined) => (hz == null ? '—' : hz >= 1000 ? `${(hz / 1000).toFixed(1)} kHz` : `${Math.round(hz)} Hz`)
