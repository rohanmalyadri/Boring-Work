# Canopy — measured results

Generated 2026-12-19 13:01 UTC by `cd backend && python -m canopy.build && python -m canopy.evaluate`. Frozen test split; thresholds fitted on calibration only.

## Headline

| Metric | Canopy | Change | n |
|---|---|---|---|
| Committed decisions that are right | 0.85 | +0.61 vs closed set | 579 rec · coverage 0.91 · CI 0.82–0.88 |
| Unknown-species AUROC | 0.89 | +0.02 vs confidence threshold | 483 rec · 95% CI 0.85–0.92 |
| Unknowns called a library species | 0.09 | -0.91 vs closed set | 318 rec |
| Calibration error of shown confidence | 0.08 | -0.42 vs confidence threshold | 165 rec · lower is better |

## Baselines versus Canopy (same test recordings)

| Metric | Closed-set baseline | Confidence threshold | Canopy | n |
|---|---|---|---|---|
| Known species: macro F1 (abstentions count as misses) | 0.79 | 0.64 | 0.64 | 165 |
| Known species: precision of 'known' calls | 0.29 | 0.80 | 0.75 | 483 |
| Unknown species: detection AUROC | n/a | 0.87 | 0.89 | 483 |
| Unknown species: F1 for 'unfamiliar' | 0.00 | 0.78 | 0.82 | 579 |
| Unknown species wrongly called a library species | 1.00 | 0.07 | 0.09 | 318 |
| Environmental noise kept out of species results | 0.00 | 0.00 | 1.00 | 96 |
| Decisions committed (coverage) | 1.00 | 1.00 | 0.91 | 579 |
| Accuracy of committed decisions | 0.24 | 0.70 | 0.85 | 579 |
| Calibration error of the confidence shown (ECE, known species) | n/a | 0.49 | 0.08 | 165 |

- **Closed-set baseline** — Library recogniser forced to name a library species for every recording (no rejection).
- **Confidence threshold** — Same recogniser; 'unfamiliar' when its top-class share is below a threshold fitted on calibration (Hendrycks & Gimpel 2017).
- **Canopy** — Four outcomes from calibrated biological evidence, reference-library novelty and calibrated P(label correct), with a grey zone that abstains.

## Noise resilience (derived test set)

Not measured: skipped with --fast

## Sound + photo of the same observation

| Input | Top-1 accuracy | n |
|---|---|---|
| Audio only | 0.82 | 17 |
| Photo only | 0.71 | 17 |
| Audio + photo (fused) | 0.94 | 17 |

Photo weight 0.5 fitted on 29 calibration recordings. Confident audio–photo conflicts in test: 1.
Open-vocabulary leads for held-out species (BioCLIP 2 over a regional checklist): top-1 0.57, top-5 0.74 (n=72).

## Camera traps (separate study)

| Metric | Value | n |
|---|---|---|
| Empty frames recognised as empty | 0.93 | 27 |
| Annotated animals detected | 0.63 | 84 |
| Species top-1 accuracy (detected, annotated species) | 0.60 | 42 |
| Precision when Canopy commits a species name | 0.80 | 20 |
| 'Unidentified' animals left unnamed (abstained) | 0.73 | 11 |

Thresholds fitted on half of the camera sequences, scored on the other half. Separate study (Vietnam/Laos); never paired with the Indian audio.

## Clustering of unfamiliar calls

| Space · unit | ARI | NMI | Purity | Clusters | Clustered | Stability | NMI recordist | n |
|---|---|---|---|---|---|---|---|---|
| BirdNET embedding (chosen) · events | 0.75 | 0.93 | 0.87 | 71 | 0.60 | 0.61 | 0.74 | 539 |
| BirdNET embedding (chosen) · recordings | 0.74 | 0.94 | 0.86 | 60 | 0.57 | 0.64 | 0.74 | 260 |
| Audio-MAE (self-supervised) · events | 0.50 | 0.87 | 0.77 | 77 | 0.60 | 0.60 | 0.76 | 539 |
| Audio-MAE (self-supervised) · recordings | 0.15 | 0.85 | 0.65 | 68 | 0.48 | 0.59 | 0.78 | 260 |
| Random control (shuffled labels, events) | -0.00 | n/a | n/a | 71 | 0.60 | n/a | n/a | 539 |

'recordings' keeps one event per recording, so repeated calls inside one file cannot inflate agreement. Clusters are formed over all unfamiliar calibration+test events without labels; scores use test events only.

## Ranking: share of top-k that is outside the library

| k | Canopy priority | Lowest confidence |
|---|---|---|
| 10 | 1.00 | 0.20 |
| 25 | 1.00 | 0.36 |
| 50 | 0.94 | 0.38 |
| 100 | 0.89 | 0.38 |

One item per test recording (its highest-priority event). Base rate of outside-library recordings: 0.55. Priority weights were set by hand before testing (documented in build.py); they were not tuned on test labels.

## Latency (this host)

- host: 4 CPU cores, no GPU (this run)
- audio processing per recording (median, s): 1.64
- audio processing per recording (p90, s): 4.61
- study build (s): 63.20
- API latency: not measured (ValueError)

## A genuine failure

**A held-out Kani Bushfrog was confidently called Waynad bush frog** (`snd_544812#e0`)

Kani Bushfrog (Pseudophilautus kani) was never in the reference library. Canopy called this test recording Waynad bush frog (Pseudophilautus wynaadensis), from the same genus, with calibrated P(label correct) 0.90 and cosine similarity 0.78 to its nearest reference — closer than 45 % of library clips are to their own neighbours. Novelty against a reference library cannot separate a species from a close relative that sounds alike; only an expert listen or a reference recording of the missing species resolves it. This is why 'known' is phrased as 'closest library match', and why low-SNR or grey-zone cases abstain.

## Negative result

A frozen general-purpose self-supervised audio encoder did not transfer to fine-grained species. Audio-MAE (pre-trained without labels on AudioSet) reached 1-NN species accuracy 0.12 versus 0.76 for the BirdNET embedding (calibration recordings against the library), unknown-species AUROC 0.45 versus 0.78, and clustering ARI 0.1456 versus 0.7414 on held-out species. On held-out recordings its clusters follow species less (NMI 0.847 vs 0.9377) and recordists more (recordist NMI 0.7761 vs 0.7358). Canopy therefore chooses the discovery space by measured agreement on the calibration split rather than assuming self-supervision helps. 

## Research conclusion

On recordings from recordists and species it never saw during fitting, 85% of the decisions Canopy commits to are right (closed-set classifier 24%, confidence threshold 70%), unknown species wrongly named as library species fall from 1.00 to 0.09, and 100% of environmental noise stays out of the results. The price is known-species recall: macro F1 is 0.64 against 0.79 for the closed set, because recordings of library species from new recordists are sometimes flagged unfamiliar or left undecided rather than named. Novelty against an explicit reference library separates unknown species with AUROC 0.89 (above the confidence-threshold baseline at 0.87). The research conclusion is that open-set field triage is better served by measuring distance to verifiable references and abstaining in a calibrated grey zone than by thresholding a classifier's confidence — and that its main remaining error is close relatives of library species, which only new reference recordings can fix.

## Design choices measured on the calibration split

| Choice | Value | Note |
|---|---|---|
| Recogniser on birdnet_emb | 0.706 | calibration macro F1 |
| Recogniser on ssl_emb | 0.113 | calibration macro F1 |
| Recogniser on concat | 0.630 | calibration macro F1 |
| Recogniser on birdnet_head_library | 0.669 | calibration macro F1 |
| Novelty score: knn_birdnet | 0.783 | calibration AUROC, known vs held-out |
| Novelty score: knn_ssl | 0.448 | calibration AUROC, known vs held-out |
| Novelty score: knn_mean | 0.713 | calibration AUROC, known vs held-out |
| Novelty score: msp | 0.823 | calibration AUROC, known vs held-out |
| Discovery space: ssl_audiomae | 0.322 | calibration ARI vs held-out labels (NMI 0.79) |
| Discovery space: birdnet_embedding | 0.729 | calibration ARI vs held-out labels (NMI 0.89) |
| Grey-zone width (novelty percentile) | 0.000 | fitted on calibration; 0 means no grey zone was worth its coverage cost |

## Evaluation criteria

- **1 · Known-species identification accuracy** (measured): Test macro F1 0.64 (abstentions counted as misses), precision of 'known' calls 0.75; recordist-disjoint test recordings.
- **2 · Unknown / novel species detection** (measured): AUROC 0.89 vs 0.87 (confidence threshold); unknown F1 0.82; species-disjoint held-out and rare species.
- **3 · Multimodal data integration** (measured): Audio + iNaturalist photo of the same observation fused by log-linear pooling: Audio only 0.8235, Photo only 0.7059, Audio + photo (fused) 0.9412 (n=17). Geomodel plausibility and camera-trap triage reported separately.
- **4 · Noise resilience and uncertainty handling** (partial): Noise mixing not run in this evaluation. Noise rejection 1.00; ECE of shown confidence 0.076.
- **5 · Clustering quality for unknown patterns** (measured): BirdNET embedding (chosen) · events: ARI 0.7511, stability 0.6122; BirdNET embedding (chosen) · recordings: ARI 0.7414, stability 0.6378; Audio-MAE (self-supervised) · events: ARI 0.4962, stability 0.6016; Audio-MAE (self-supervised) · recordings: ARI 0.1456, stability 0.5867
- **6 · Explainability and ecological interpretability** (implemented): Every decision lists measured evidence for and against, the nearest playable reference recordings, geomodel plausibility, quality flags and the priority's additive contributions; reviewers can challenge a cluster and see the recomputed result.
- **7 · Overall functionality and innovation** (implemented): Import with audit → processing → frozen four-outcome decision → ranked queue → inspector with listening cursor → discovery atlas with reversible challenges → this validation, all on real public data.
