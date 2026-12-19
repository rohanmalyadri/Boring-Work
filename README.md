# Canopy

**What deserves a second look?**

Canopy is a review desk for field ecologists who have hundreds of recordings and time to
listen to five. It listens to every recording, separates what it knows from what it does not,
and ranks what remains so the unusual comes first. Every call is backed by evidence you can
hear: a precise selection on the spectrogram, the nearest reference recording, and the
measured values behind the decision.

Built for Ooty Hacks 2026 · Mission 02, *Beyond the Canopy — Multimodal AI for Biodiversity
Discovery & Unknown Species Recognition*.

> Every number in this README is copied from `docs/RESULTS.md`, which `python -m canopy.report`
> renders from `data/work/validation.json`. That file is written by the evaluation script
> on a frozen test split. Nothing here is a projection.

---

## What it does

| Screen | Purpose |
|---|---|
| **Field desk** | A ranked review queue, one item per recording and one per recurring pattern. A cinematic spectrogram with a listening cursor and click-to-select call bounds. |
| **Inspector** | One observation's evidence: calibrated probability kept separate from similarity, evidence for and against, what would resolve it, the nearest reference to A/B, the linked photo, the priority's additive contributions, review decisions with undo, and exports. |
| **Discovery atlas** | Unfamiliar calls grouped by sound similarity. Each pattern has representatives you can play, plus recordist, site and repeat diagnostics. **Challenge this finding** lets you exclude a recordist, collapse repeated clips or mute a linked source; the server recomputes and shows a reversible before/after. **Scientific brief** (optional) drafts hypotheses with an Adaption Labs model and checks every number and species name against the evidence that was sent. |
| **Camera traps** | Every camera-trap frame with its MegaDetector boxes and the reasoning behind *named*, *animal, species withheld* or *empty*: BioCLIP's top three against the fitted naming threshold, the dataset's own annotation shown for evaluation only, activity by hour, and the held-out reliability figures. |
| **Trends** | Biodiversity trends and ecological correlations from the blind-analysed recordings: diel and monthly shares normalised by effort, a species-by-time heatmap, co-occurrence (PMI), site cells, and Spearman correlations with bootstrap CIs. Every chart has a table view. |
| **Validation** | Baselines against Canopy on the same test recordings: robustness, fusion, camera traps, clustering, ranking, latency, a genuine failure, a negative result and the research conclusion. |

Every event receives one of four outcomes, never a forced label:

* **Known species** — close to the reference library, and the calibrated P(label correct) clears a threshold.
* **Potentially unfamiliar** — strong biological evidence, but farther from the library than library recordings are from each other.
* **Environmental noise** — the calibrated biological evidence is too weak (rain, wind, engines…).
* **Ambiguous** — the signal is unusable (low SNR, clipping, too short), the call is biological but not strongly enough to be called unfamiliar, or it sits near the library without a confident label. Canopy abstains.

## Headline results (frozen test split)

Test recordings come from recordists (for known species) and species (for unknowns) that were never
used for fitting. See [`docs/RESULTS.md`](docs/RESULTS.md) for every table, and `docs/validation.json` for the raw values.

| | Canopy | Closed-set classifier | Confidence threshold |
|---|---|---|---|
| Committed decisions that are right | **0.83** (coverage 0.92, CI 0.80–0.86) | 0.34 | 0.70 |
| Unknown-species AUROC | **0.88** (CI 0.85–0.91) | — | 0.86 |
| Unknown species wrongly named as library species | **0.08** | 1.00 | 0.09 |
| Environmental noise kept out of species results | **0.99** | 0.00 | 0.00 |
| Calibration error of the confidence shown (ECE) | **0.05** | — | 0.47 |
| Known-species macro F1 (abstentions count as misses) | 0.62 | **0.78** | 0.62 |

The last row is the price Canopy pays: it abstains or flags rather than naming. Other measured results:

* **Fusion.** Sound plus the photo of the same observation reaches top-1 0.95, against 0.86 for audio alone and 0.74 for the photo alone (n = 43, so the CIs are wide).
* **Discovery.** Unfamiliar calls cluster by species at ARI 0.75 on held-out recordings (shuffled control 0.00). 123 of 142 patterns recur across independent recordists.
* **Ranking.** 96 % of the top 25 by priority are outside the library, against 40 % for "lowest confidence first" (base rate 0.50).
* **Robustness.** Under rain at 10 dB SNR, known-species F1 falls from 0.58 to 0.44 while unknowns named as library species stay at or below 0.07.
* **Negative result.** A frozen self-supervised encoder (Audio-MAE) did not transfer to fine-grained species, and a contrastive head adapted to this soundscape without labels helped only partly (calibration ARI 0.19 → 0.25, against 0.56 for BirdNET).

## How it works

```
import audit ─▶ decode ─▶ 3 s windows ─▶ BirdNET+ V3.0 (scores + 1280-d embedding)
  (signature,            (1.5 s hop)    Audio-MAE ViT-B/16 (self-supervised, 768-d)
   size, SHA-256,                       quality: SNR over own floor, flatness, clipping,
   duplicates)                          dominant band
                         └─▶ events: runs of active windows, split when the caller changes;
                             bounds refined in time and frequency
                         └─▶ frozen decision model (fitted on library + calibration only)
                               • library recogniser (logistic regression on the embedding,
                                 blended with BirdNET's head restricted to library species)
                               • biological evidence vs noise (Platt-calibrated)
                               • novelty = k-NN distance to the reference library, as a
                                 percentile of the library's own spread
                               • calibrated P(top label correct)
                               • four outcomes with a grey zone (thresholds grid-fitted)
                         └─▶ photo of the same observation: BioCLIP 2 zero-shot → late fusion
                         └─▶ BirdNET+ geomodel: plausibility and expected species missing
                             from the library (evidence only, never a decision)
                         └─▶ discovery: HDBSCAN over unfamiliar events in the space chosen on
                             calibration (BirdNET · Audio-MAE · a contrastive head trained
                             self-supervised on this study's unlabelled audio); background-
                             window control; recordist diagnostics
                         └─▶ transparent priority = Σ weighted evidence − artefact penalty
```

**Scientific guard rails**

* **Species held out from the library.** Whole species are held out to simulate unknowns. BirdNET's head scores for those species are masked from every decision component.
* **Disjoint splits.** Knowns are split by recordist and unknowns by species. Every threshold, weight and model choice is fitted on the library and calibration splits; `evaluate.py` scores the test split once.
* **Similarity is not probability.** Cosine similarity and calibrated probability are separate fields, labelled differently everywhere.
* **Reviews stay out of training.** Reviewer decisions are stored with undo and never become training labels.
* **Coarse locations.** Exports and the interface use 0.25° cells, and iNaturalist's own obscuring of sensitive taxa is respected.

## Trends and ecological correlations

Measured on the 1,692 recordings Canopy analysed blind (calibration and test splits), over
168 site cells of 0.25°; correlations use the cells with at least 5 recordings
(`docs/ecology.json`, written by `python -m canopy.ecology`). Spearman ρ, 95% bootstrap CI:

| Relationship | ρ [95% CI] | Reading |
|---|---|---|
| Recording effort vs Species detected | 0.84 [0.75, 0.91] | Positive association; the 95% CI excludes zero. |
| Recording effort vs Species per 5 recordings (rarefied) | 0.19 [-0.04, 0.41] | No clear association; the 95% CI includes zero. |
| Latitude (0.25° cell) vs Species per 5 recordings | -0.05 [-0.24, 0.16] | No clear association; the 95% CI includes zero. |
| Geomodel score of the top expected species missing from the library vs Share of recordings with unfamiliar calls | -0.20 [-0.41, 0.03] | No clear association; the 95% CI includes zero. |
| Share of noise-only recordings vs Share of recordings with unfamiliar calls | -0.12 [-0.28, 0.05] | No clear association; the 95% CI includes zero. |

The first two rows are the point: raw species counts track recording effort closely (ρ 0.84), and the
association largely disappears once richness is rarefied to 5 recordings per cell (exact sample-based
rarefaction, Gotelli & Colwell 2001). No ecological correlation survives that correction in this stand-in data,
and the Trends screen says so rather than drawing a trend line through effort.

## Scientific brief (Adaption Labs)

On a pattern in the atlas, **Draft brief** sends a hosted Adaption Labs model (`gemma-4-31b-it` by default,
OpenAI-compatible API) the derived evidence Canopy already measured: counts, similarities, frequency band,
months, hours, library and geomodel species names, quality flags and system-level test metrics. It never sends
audio, images, coordinates, site, media or recordist identifiers, and **See exactly what is sent** shows the
payload before anything leaves the machine. The model explains; it never decides an outcome.

Every number and species name in the reply is checked against that payload. If anything fails, the model
gets one correction round naming the unsupported items; whatever still fails is marked in the brief and the
verdict says so. First real run (pattern P130): 27 of 27 numbers grounded on the first attempt, 1.7 s,
1,631 tokens. The prompt forbids outside knowledge, which keeps it honest but also shallow: it did not say
that the dominant observer label, *Indopurana cheeveeda*, is a cicada.

The key is read from `ADAPTION_API_KEY` or entered in the app, where it is stored on this computer only
(owner-readable file) and can only be changed from localhost.

## Requirements A–F

| | Requirement | Where it lives | Evidence |
|---|---|---|---|
| **A** | Preprocessing & integration of audio, images and tables; missing values, duplicates and inconsistent annotations | `canopy/ingest.py` (signature sniffing, decode checks, SHA-256 and perceptual-hash duplicates, path safety); `data_tools/build_manifest.py` (IST normalisation, taxonomy roll-up, coarse cells); camera-trap label normalisation | `/api/audit`, import dialog, `data/manifests/` |
| **B** | Acoustic & visual recognition under noise, overlap, blur and occlusion | `canopy/process_audio.py` (events split on caller change, SNR above each recording's floor, flatness, clipping, dominant band); `canopy/process_images.py` (BioCLIP 2 on photos; MegaDetector v6 + BioCLIP 2 on camera-trap crops; sharpness) | Robustness and camera-trap tables |
| **C** | Multimodal fusion, conflicts, missing modalities, ecological plausibility | `canopy/store.py::fusion` (log-linear pooling, weight fitted on calibration; conflicts shown, not averaged away); geomodel plausibility | Missing-modality table; inspector |
| **D** | Self-supervised representations & pattern discovery | Audio-MAE features; `canopy/ssl_adapt.py`, a COLA-style contrastive head trained without labels on the study's own windows (library + calibration recordings only); HDBSCAN over unfamiliar events in the space chosen by calibration ARI among the three; background-window cohesion control; repeat and recordist diagnostics; challenge-and-recompute | Clustering table, negative result, atlas |
| **E** | Open-set: known / unfamiliar / noise / ambiguous, with no forced classification | `canopy/build.py`, `canopy/scorer.py` | Unknown AUROC, false-known rate, coverage, ECE |
| **F** | Ecological intelligence, explainability, prioritisation | `canopy/explain.py` (only measured values), geomodel, transparent priority (`build.py::rank`), exports; `canopy/ecology.py` (effort-normalised trends, exact rarefaction, correlations with bootstrap CIs, co-occurrence); `canopy/brief.py` (grounded scientific brief) | Ranking precision@k; inspector; Trends; `docs/ecology.json` |

## Data (real, public, licensed)

| Dataset | Use | Licence |
|---|---|---|
| iNaturalist research-grade **sound** observations from Kerala, Karnataka, Tamil Nadu and Goa, with the photos attached to the same observations | Library, calibration and test recordings; same-observation photos | Per file: CC0 / CC BY / CC BY-NC / CC BY-SA / CC BY-NC-SA (kept in the manifest) |
| ESC-50 (12 environmental-noise classes, plus insects, crickets and frogs as unlabelled biology) | Noise references; robustness mixing | CC BY-NC 3.0 |
| LILA BC · SWG Camera Traps (Vietnam and Laos) | A separate image study, **never paired with the Indian audio** | CDLA-Permissive 1.0 |

`data/manifests/sample_manifest.csv` records every file's source URL, licence, attribution,
recordist, 0.25° cell, local time and label. `data/manifests/split.json` freezes the split
(seed 20261219):

* Library species have ≥ 8 observations from ≥ 3 recordists. 20 % of eligible species are held out entirely and divided species-disjointly between calibration and test.
* Rarer species never enter the library and are also divided species-disjointly.
* Library-species recordings are split by recordist: 60 % library, 20 % calibration, 20 % test.
* ESC-50 folds 1–3 form the library, fold 4 calibration and fold 5 test.

Fixtures and evaluation results are kept apart. Unit tests synthesise their own audio, and
nothing in `tests/` is read by the evaluation.

## Run it

```bash
./run.sh setup      # .venv + pinned requirements, MegaDetector env, frontend build
./run.sh data       # fetch the public sample (polite, cached, resumable)
./run.sh pipeline   # audit → audio → images → build → evaluate   (CPU only)
./run.sh            # serve on http://127.0.0.1:8000
./run.sh test       # tests (unit + integration against the built study)
```

The individual steps are `cd backend && python -m canopy.cli {audit | process-audio | reband | process-images | build | evaluate | serve}`,
then `python -m canopy.report` to regenerate `docs/RESULTS.md`.

**Host assumptions.** The pipeline needs CPU only; it was built on 4 cores with 15 GB RAM and
no GPU. Audio processing takes about 1.5 s per recording (median), and model weights are
about 3 GB on first download. Nothing is uploaded anywhere: imports stay in `data/work/imports/`.

## Desktop app and download site

Canopy ships as a desktop app for Windows, macOS and Linux, plus a one-page download site (`site/`).

* **App** (`desktop/`): an Electron window over a bundled local server (`packaging/build_server.py`,
  PyInstaller, 250 MB, no torch). The server listens on 127.0.0.1 only, picks a free port, and keeps the
  study, reviews and settings in the user's app-data folder.
* **Study pack** (`python -m canopy.pack build`): the analysed study in one 1.25 GB zip. Audio is re-encoded
  to Opus (first 30.5 s, the analysed part), images are resized, user reviews are stripped, and files carry
  checksums. On first run the app offers **Choose study pack…** or a download address. The installer refuses
  paths outside the data folder and verifies the checksums.
* **Viewer install.** Browsing, listening, challenges, reviews, trends, camera traps and briefs all work.
  Scoring *new* recordings needs the analysis models (2.4 GB) and torch, which the app does not bundle. An
  import still audits the files and says plainly that they were not scored. Use the developer setup above
  for that.
* **Builds** (`.github/workflows/desktop.yml`): native builds on Windows, macOS (Apple silicon and Intel)
  and Linux, run by hand or on a `v*` tag. Each build smoke-tests the bundled server. A tag creates a
  **draft** release only. Builds are unsigned, so Windows SmartScreen and macOS Gatekeeper ask once.
* **Verified here (Linux):** the AppImage and .deb build; the packaged app starts its server and opens the
  field desk in 6–7 s; a fresh data folder shows the setup screen; installing the pack through it loads the
  full study with playable Opus audio. CI has built and smoke-tested the server on Windows, macOS and Linux; the app window has been driven only on Linux.

```bash
cd frontend && npm ci && npm run build && cd ..
.venv/bin/python packaging/build_server.py          # -> desktop/server/
cd desktop && npm ci && npx electron-builder --linux AppImage deb --x64 --publish never
```

## Models

| Model | Role | Source · licence |
|---|---|---|
| BirdNET+ V3.0 acoustic model (ONNX) | Window scores and 1,280-d embedding | Zenodo record 24362980 · weights under the licence stated there |
| BirdNET+ Geomodel V4.0 | Location/week plausibility, expected species | Same release |
| Audio-MAE ViT-B/16, AudioSet-2M, self-supervised | Self-supervised acoustic features | `hf-hub:gaunernst/vit_base_patch16_1024_128.audiomae_as2m` · CC BY 4.0 |
| BioCLIP 2 | Zero-shot species from photos and camera-trap crops | `hf-hub:imageomics/bioclip-2` · see model card |
| MegaDetector v6 (YOLOv10-c) | Animal / person / vehicle detection on camera traps | Zenodo record 15398270 (PytorchWildlife) · run with `ultralytics` (AGPL-3.0) in a separate environment |
| Adaption Labs hosted LLM (`gemma-4-31b-it` by default; any model the key lists) | Optional, user-initiated scientific brief; explanation only, grounded against the evidence sent | api.prod.adaptionlabs.ai · your own key |

## Limitations (read before trusting a result)

* **Simulated unknowns.** Unknowns are species held out from *our* library. BirdNET's embedding network was trained by its authors on many of them, so a truly undescribed species could look less distinct than these do.
* **False names remain.** 38 held-out test recordings still received a library name: 8 went to a close relative, 30 to another family. With one label per recording, some may be another bird in the same file. The validation page shows the most confident case, chosen by rule.
* **Opportunistic citizen-science data.** Effort is uneven, so counts are not abundance. Recordings are short, and only the first 30 s are analysed.
* **Small fusion sample.** Fusion is measured on the few test recordings whose observation also has a photo, so the CIs are wide.
* **No pairing across studies.** Camera traps come from a different region and are evaluated separately. No image is ever shown as if it were captured with a recording.
* **Trends follow effort.** Citizen-science recordings cluster where and when people record. Rates are divided by effort and richness is rarefied, but absence of a correlation here is not absence in nature.
* **The brief is a draft.** Grounding catches invented numbers and species, not a wrong inference from true numbers. Read it as a colleague's note, not a result.
* **Hand-set priority weights.** The weights were fixed before testing, and ranking is a triage order, not a probability of discovery.

## Citations

* Kahl, S., Wood, C. M., Eibl, M., & Klinck, H. (2021). BirdNET: A deep learning solution for avian diversity monitoring. *Ecological Informatics*, 61, 101236.
* Huang, P.-Y., Xu, H., Li, J., Baevski, A., Auli, M., Galuba, W., Metze, F., & Feichtenhofer, C. (2022). Masked Autoencoders that Listen. *NeurIPS 2022*.
* Stevens, S., et al. (2024). BioCLIP: A Vision Foundation Model for the Tree of Life. *CVPR 2024*. (BioCLIP 2 weights: `imageomics/bioclip-2`.)
* Beery, S., Morris, D., & Yang, S. (2019). Efficient Pipeline for Camera Trap Image Review. arXiv:1907.06772.
* Piczak, K. J. (2015). ESC: Dataset for Environmental Sound Classification. *Proc. ACM Multimedia*, 1015–1018.
* Hendrycks, D., & Gimpel, K. (2017). A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. *ICLR 2017*.
* Sun, Y., Ming, Y., Zhu, X., & Li, Y. (2022). Out-of-Distribution Detection with Deep Nearest Neighbors. *ICML 2022*.
* Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML 2017*.
* Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*.
* Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-Based Clustering Based on Hierarchical Density Estimates. *PAKDD 2013*.
* Saeed, A., Grangier, D., & Zeghidour, N. (2021). Contrastive Learning of General-Purpose Audio Representations. *ICASSP 2021*.
* Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A Simple Framework for Contrastive Learning of Visual Representations. *ICML 2020*.
* McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426.
* Gotelli, N. J., & Colwell, R. K. (2001). Quantifying biodiversity: procedures and pitfalls in the measurement and comparison of species richness. *Ecology Letters*, 4(4), 379–391.

See also [`STATUS.md`](STATUS.md) and [`docs/DEMO.md`](docs/DEMO.md).
