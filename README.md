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
| **Discovery atlas** | Unfamiliar calls grouped by sound similarity. Each pattern has representatives you can play, plus recordist, site and repeat diagnostics. **Challenge this finding** lets you exclude a recordist, collapse repeated clips or mute a linked source; the server recomputes and shows a reversible before/after. |
| **Validation** | Baselines against Canopy on the same test recordings: robustness, fusion, camera traps, clustering, ranking, latency, a genuine failure, a negative result and the research conclusion. |

Every event receives one of four outcomes, never a forced label:

* **Known species** — close to the reference library, and the calibrated P(label correct) clears a threshold.
* **Potentially unfamiliar** — strong biological evidence, but farther from the library than library recordings are from each other.
* **Environmental noise** — the calibrated biological evidence is too weak (rain, wind, engines…).
* **Ambiguous** — low signal, clipping, too short, or inside a calibrated grey zone. Canopy abstains.

## Headline results (frozen test split)

See [`docs/RESULTS.md`](docs/RESULTS.md) for every table. The headline numbers are filled in from that file after the final run (see *Status*).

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

## Requirements A–F

| | Requirement | Where it lives | Evidence |
|---|---|---|---|
| **A** | Preprocessing & integration of audio, images and tables; missing values, duplicates and inconsistent annotations | `canopy/ingest.py` (signature sniffing, decode checks, SHA-256 and perceptual-hash duplicates, path safety); `data_tools/build_manifest.py` (IST normalisation, taxonomy roll-up, coarse cells); camera-trap label normalisation | `/api/audit`, import dialog, `data/manifests/` |
| **B** | Acoustic & visual recognition under noise, overlap, blur and occlusion | `canopy/process_audio.py` (events split on caller change, SNR above each recording's floor, flatness, clipping, dominant band); `canopy/process_images.py` (BioCLIP 2 on photos; MegaDetector v6 + BioCLIP 2 on camera-trap crops; sharpness) | Robustness and camera-trap tables |
| **C** | Multimodal fusion, conflicts, missing modalities, ecological plausibility | `canopy/store.py::fusion` (log-linear pooling, weight fitted on calibration; conflicts shown, not averaged away); geomodel plausibility | Missing-modality table; inspector |
| **D** | Self-supervised representations & pattern discovery | Audio-MAE features; `canopy/ssl_adapt.py`, a COLA-style contrastive head trained without labels on the study's own windows (library + calibration recordings only); HDBSCAN over unfamiliar events in the space chosen by calibration ARI among the three; background-window cohesion control; repeat and recordist diagnostics; challenge-and-recompute | Clustering table, negative result, atlas |
| **E** | Open-set: known / unfamiliar / noise / ambiguous, with no forced classification | `canopy/build.py`, `canopy/scorer.py` | Unknown AUROC, false-known rate, coverage, ECE |
| **F** | Ecological intelligence, explainability, prioritisation | `canopy/explain.py` (only measured values), geomodel, transparent priority (`build.py::rank`), exports | Ranking precision@k; inspector |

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

## Models

| Model | Role | Source · licence |
|---|---|---|
| BirdNET+ V3.0 acoustic model (ONNX) | Window scores and 1,280-d embedding | Zenodo record 24362980 · weights under the licence stated there |
| BirdNET+ Geomodel V4.0 | Location/week plausibility, expected species | Same release |
| Audio-MAE ViT-B/16, AudioSet-2M, self-supervised | Self-supervised acoustic features | `hf-hub:gaunernst/vit_base_patch16_1024_128.audiomae_as2m` · CC BY 4.0 |
| BioCLIP 2 | Zero-shot species from photos and camera-trap crops | `hf-hub:imageomics/bioclip-2` · see model card |
| MegaDetector v6 (YOLOv10-c) | Animal / person / vehicle detection on camera traps | Zenodo record 15398270 (PytorchWildlife) · run with `ultralytics` (AGPL-3.0) in a separate environment |

## Limitations (read before trusting a result)

* **Simulated unknowns.** Unknowns are species held out from *our* library. BirdNET's embedding network was trained by its authors on many of them, so a truly undescribed species could look less distinct than these do.
* **Close relatives.** The main remaining error is a close relative of a library species called known. The validation page shows a real case (a held-out bush frog called as its congener).
* **Opportunistic citizen-science data.** Effort is uneven, so counts are not abundance. Recordings are short, and only the first 30 s are analysed.
* **Small fusion sample.** Fusion is measured on the few test recordings whose observation also has a photo, so the CIs are wide.
* **No pairing across studies.** Camera traps come from a different region and are evaluated separately. No image is ever shown as if it were captured with a recording.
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

See also [`STATUS.md`](STATUS.md) and [`docs/DEMO.md`](docs/DEMO.md).
