# Canopy — measured results

Generated 2026-12-19 13:42 UTC by `cd backend && python -m canopy.build && python -m canopy.evaluate`. Frozen test split; thresholds fitted on calibration only.

## Headline

| Metric | Canopy | Change | n |
|---|---|---|---|
| Committed decisions that are right | 0.83 | +0.49 vs closed set | 908 rec · coverage 0.92 · CI 0.80–0.86 |
| Unknown-species AUROC | 0.88 | +0.02 vs confidence threshold | 812 rec · 95% CI 0.85–0.91 |
| Unknowns called a library species | 0.08 | -0.92 vs closed set | 452 rec |
| Calibration error of shown confidence | 0.05 | -0.42 vs confidence threshold | 360 rec · lower is better |

## Baselines versus Canopy (same test recordings)

| Metric | Closed-set baseline | Confidence threshold | Canopy | n |
|---|---|---|---|---|
| Known species: macro F1 (abstentions count as misses) | 0.78 | 0.62 | 0.62 | 360 |
| Known species: precision of 'known' calls | 0.38 | 0.83 | 0.82 | 812 |
| Unknown species: detection AUROC | n/a | 0.86 | 0.88 | 812 |
| Unknown species: F1 for 'unfamiliar' | 0.00 | 0.75 | 0.81 | 908 |
| Unknown species wrongly called a library species | 1.00 | 0.09 | 0.08 | 452 |
| Environmental noise kept out of species results | 0.00 | 0.00 | 0.99 | 96 |
| Decisions committed (coverage) | 1.00 | 1.00 | 0.92 | 908 |
| Accuracy of committed decisions | 0.34 | 0.70 | 0.83 | 908 |
| Calibration error of the confidence shown (ECE, known species) | n/a | 0.47 | 0.05 | 360 |

- **Closed-set baseline** — Library recogniser forced to name a library species for every recording (no rejection).
- **Confidence threshold** — Same recogniser; 'unfamiliar' when its top-class share is below a threshold fitted on calibration (Hendrycks & Gimpel 2017).
- **Canopy** — Four outcomes from calibrated biological evidence, reference-library novelty and calibrated P(label correct), with a grey zone that abstains.

## Noise resilience (derived test set)

| Condition | Known F1 | Abstain | Called noise | Unknown → known | n |
|---|---|---|---|---|---|
| clean (15 s) | 0.58 | 0.10 | 0.00 | 0.07 | 220 |
| rain 20 dB SNR | 0.56 | 0.09 | 0.02 | 0.05 | 220 |
| rain 10 dB SNR | 0.44 | 0.07 | 0.08 | 0.05 | 220 |
| rain 5 dB SNR | 0.30 | 0.10 | 0.12 | 0.04 | 220 |
| rain 0 dB SNR | 0.24 | 0.12 | 0.18 | 0.03 | 220 |

Derived test set: 220 test recordings (110 library species, 110 outside-library), first 15 s, mixed with ESC-50 fold-5 rain at fixed SNR. The full pipeline (segmentation, models, frozen decision rule) runs on each noisy copy.

## Sound + photo of the same observation

| Input | Top-1 accuracy | n |
|---|---|---|
| Audio only | 0.86 | 43 |
| Photo only | 0.74 | 43 |
| Audio + photo (fused) | 0.95 | 43 |

Photo weight 0.5 fitted on 45 calibration recordings. Confident audio–photo conflicts in test: 4.
Open-vocabulary leads for held-out species (BioCLIP 2 over a regional checklist): top-1 0.58, top-5 0.72 (n=109).

## Camera traps (separate study)

| Metric | Value | n |
|---|---|---|
| Empty frames recognised as empty | 0.89 | 18 |
| Annotated animals detected | 0.74 | 94 |
| Species top-1 accuracy (detected, annotated species) | 0.45 | 64 |
| Precision when Canopy commits a species name | 0.57 | 44 |
| 'Unidentified' animals left unnamed (abstained) | 0.50 | 6 |

Thresholds fitted on half of the camera sequences, scored on the other half. Separate study (Vietnam/Laos); never paired with the Indian audio.

## Clustering of unfamiliar calls

| Space · unit | ARI | NMI | Purity | Clusters | Clustered | Stability | NMI recordist | n |
|---|---|---|---|---|---|---|---|---|
| BirdNET embedding (chosen) · events | 0.72 | 0.93 | 0.87 | 90 | 0.58 | 0.62 | 0.77 | 749 |
| BirdNET embedding (chosen) · recordings | 0.75 | 0.94 | 0.87 | 78 | 0.57 | 0.58 | 0.76 | 387 |
| Audio-MAE (self-supervised) · events | 0.47 | 0.86 | 0.78 | 113 | 0.58 | 0.57 | 0.80 | 749 |
| Audio-MAE (self-supervised) · recordings | 0.12 | 0.82 | 0.64 | 98 | 0.47 | 0.55 | 0.80 | 387 |
| Self-supervised adapted (contrastive) · events | 0.54 | 0.88 | 0.84 | 127 | 0.71 | 0.57 | 0.82 | 749 |
| Self-supervised adapted (contrastive) · recordings | 0.16 | 0.84 | 0.72 | 125 | 0.56 | 0.55 | 0.82 | 387 |
| Random control (shuffled labels, events) | 0.00 | n/a | n/a | 90 | 0.58 | n/a | n/a | 749 |

'recordings' keeps one event per recording, so repeated calls inside one file cannot inflate agreement. Clusters are formed over all unfamiliar calibration+test events without labels; scores use test events only.

## Ranking: share of top-k that is outside the library

| k | Canopy priority | Lowest confidence |
|---|---|---|
| 10 | 0.90 | 0.40 |
| 25 | 0.96 | 0.40 |
| 50 | 0.96 | 0.40 |
| 100 | 0.88 | 0.45 |

One item per test recording (its highest-priority event). Base rate of outside-library recordings: 0.50. Priority weights were set by hand before testing (documented in build.py); they were not tuned on test labels.

## Latency (this host)

- host: 4 CPU cores, no GPU (this run)
- audio processing per recording (median, s): 1.60
- audio processing per recording (p90, s): 4.22
- study build (s): 164.70
- queue API, 50 items (median ms): 124.10
- observation API (median ms): 26.00

## A genuine failure

**A held-out Greater Coucal (Southern) was confidently called Blyth's Reed Warbler** (`snd_1276308#e3`)

Greater Coucal (Southern) (Centropus sinensis) was never in the reference library. Canopy called this test recording Blyth's Reed Warbler (Acrocephalus dumetorum), from a different family, with calibrated P(label correct) 0.98 and cosine similarity 0.81 to its nearest reference — closer than 19 % of library clips are to their own neighbours. The two are not close relatives. The source label names one observed species for the whole recording, and this recording has 6 detected events, so the call Canopy matched may be another bird in the same recording; the label alone cannot tell, and only a listen resolves it. The evaluation counts it as an error either way. This case was chosen by rule (the most confident wrong 'known' call on held-out species), not picked by hand. It is why 'known' is phrased as 'closest library match', and why uncertain or low-SNR cases abstain.

How the 38 held-out recordings still given a library name relate to that name (taxonomy of the source label):

| Relation | Recordings |
|---|---|
| Same genus | 4 |
| Same family | 4 |
| Different family | 30 (of which 16 contain more than one detected call) |

## Negative result

A frozen general-purpose self-supervised audio encoder did not transfer to fine-grained species. Audio-MAE (pre-trained without labels on AudioSet) reached 1-NN species accuracy 0.17 versus 0.77 for the BirdNET embedding (calibration recordings against the library), unknown-species AUROC 0.46 versus 0.79, and clustering ARI 0.12 versus 0.75 on held-out species. On held-out recordings its clusters follow species less (NMI 0.82 vs 0.94) and recordists more (recordist NMI 0.80 vs 0.76). Canopy therefore chooses the discovery space by measured agreement on the calibration split rather than assuming self-supervision helps. Adapting to this soundscape without labels helped only partly: a contrastive head trained on the study's own unlabelled windows (library and calibration recordings) raised calibration ARI from 0.19 (raw Audio-MAE) to 0.25, but stayed below the BirdNET embedding (0.56), so it was not selected; on held-out test recordings its ARI was 0.16. In the biological-vs-noise evidence model the self-supervised features do not add measurable signal (calibration AUROC 0.997 with, 0.996 without).

## Research conclusion

On recordings from recordists and species it never saw during fitting, 83% of the decisions Canopy commits to are right (closed-set classifier 34%, confidence threshold 70%), unknown species wrongly named as library species fall from 1.00 to 0.08, 99% of environmental noise stays out of the results, and the confidence shown is calibrated (ECE 0.05 against 0.47). The price is known-species recall: macro F1 is 0.62 against 0.78 for the closed set, because recordings of library species from new recordists are sometimes flagged unfamiliar or left undecided rather than named. Novelty against an explicit reference library separates unknown species with AUROC 0.88, a small margin over the confidence-threshold baseline (0.86); most of the gain comes from calibration, noise rejection and abstention rather than from ranking unknowns better. Of the 38 held-out recordings still given a library name, 8 went to a close relative (same genus or family) and 30 to another family (16 of those recordings contain more than one detected call, so another bird in the same recording may explain some of them; one label per recording cannot tell). The research conclusion is that open-set field triage is better served by measuring distance to verifiable references and abstaining when calibrated confidence is low than by thresholding a classifier's confidence; the false names that remain can only be resolved by listening and by new reference recordings.

## Design choices measured on the calibration split

| Choice | Value | Note |
|---|---|---|
| Recogniser: BirdNET embedding | 0.781 | calibration macro F1 |
| Recogniser: Audio-MAE embedding | 0.200 | calibration macro F1 |
| Recogniser: both embeddings concatenated | 0.709 | calibration macro F1 |
| Recogniser: BirdNET head, library species only | 0.718 | calibration macro F1 |
| Novelty score: k-NN distance, BirdNET space | 0.790 | calibration AUROC, known vs held-out |
| Novelty score: k-NN distance, Audio-MAE space | 0.459 | calibration AUROC, known vs held-out |
| Novelty score: k-NN distance, mean of both spaces | 0.734 | calibration AUROC, known vs held-out |
| Novelty score: classifier confidence (baseline) | 0.848 | calibration AUROC, known vs held-out; baseline only, never eligible: Canopy's novelty must point to a playable reference recording |
| Discovery space: Audio-MAE (self-supervised) | 0.187 | calibration ARI vs held-out labels (NMI 0.75) |
| Discovery space: BirdNET embedding | 0.563 | calibration ARI vs held-out labels (NMI 0.85) |
| Discovery space: self-supervised adapted head | 0.248 | calibration ARI vs held-out labels (NMI 0.78) |
| Biological evidence with self-supervised features | 0.997 | calibration AUROC; without them 0.996 |
| Grey-zone width (novelty percentile) | 0.000 | fitted on calibration; 0 means no grey zone was worth its coverage cost |

## Evaluation criteria

- **1 · Known-species identification accuracy** (measured): Test macro F1 0.62 (abstentions counted as misses), precision of 'known' calls 0.82; recordist-disjoint test recordings.
- **2 · Unknown / novel species detection** (measured): AUROC 0.88 vs 0.86 (confidence threshold); unknown F1 0.81; species-disjoint held-out and rare species.
- **3 · Multimodal data integration** (measured): Audio + iNaturalist photo of the same observation fused by log-linear pooling: Audio only 0.86, Photo only 0.74, Audio + photo (fused) 0.95 (n=43). Geomodel plausibility and camera-trap triage reported separately.
- **4 · Noise resilience and uncertainty handling** (measured): clean (15 s): F1 0.58, abstain 0.10 · rain 20 dB SNR: F1 0.56, abstain 0.09 · rain 10 dB SNR: F1 0.44, abstain 0.07 · rain 5 dB SNR: F1 0.30, abstain 0.10 · rain 0 dB SNR: F1 0.24, abstain 0.12. Noise rejection 0.99; ECE of shown confidence 0.05.
- **5 · Clustering quality for unknown patterns** (measured): BirdNET embedding (chosen) · events: ARI 0.72, stability 0.62; BirdNET embedding (chosen) · recordings: ARI 0.75, stability 0.58; Audio-MAE (self-supervised) · events: ARI 0.47, stability 0.57; Audio-MAE (self-supervised) · recordings: ARI 0.12, stability 0.55; Self-supervised adapted (contrastive) · events: ARI 0.54, stability 0.57; Self-supervised adapted (contrastive) · recordings: ARI 0.16, stability 0.55
- **6 · Explainability and ecological interpretability** (implemented): Every decision lists measured evidence for and against, the nearest playable reference recordings, geomodel plausibility, quality flags and the priority's additive contributions; reviewers can challenge a cluster and see the recomputed result.
- **7 · Overall functionality and innovation** (implemented): Import with audit → processing → frozen four-outcome decision → ranked queue → inspector with listening cursor → discovery atlas with reversible challenges → this validation, all on real public data.
