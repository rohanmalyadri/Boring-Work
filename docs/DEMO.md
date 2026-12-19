# Canopy — 90-second demo script

Setup: `./run.sh` → http://127.0.0.1:8000 at 1440×900, sound on. Everything shown runs on
the frozen study. Nothing is staged, and every number on screen comes from the build or the
evaluation.

| Time | On screen | Say |
|---|---|---|
| 0:00–0:10 | **Field desk** opens. The hero reads *What deserves a second look?*; the #1 queue item is amber. | "A field ecologist has thousands of recordings and time for five. Canopy listens to all of them and asks one question: what deserves a second look?" |
| 0:10–0:25 | The #1 item is pattern **P130**. Press **Play**. The listening cursor sweeps the spectrogram. Click an event box; the amber selection snaps to its exact bounds, and **Replay selection** loops it. | "Every decision is anchored to sound you can hear, with precise time and frequency bounds. This call recurs in 11 recordings from 9 independent recordists, and the closest any of them comes to the reference library is 0.69 similarity." |
| 0:25–0:40 | **Inspect evidence.** Point at *P(label correct)* versus *Nearest similarity*, then Evidence for / against / What would resolve it. Press **A · this / B · reference** to compare with the nearest library recording. | "Calibrated probability and similarity are different quantities, and Canopy never mixes them. It states what supports the call, what argues against it, and what would settle it." |
| 0:40–0:55 | **Open in atlas.** The selected point keeps its amber identity; the pattern's representatives play in place. Point at *Source labels (evaluation only)*. | "Unfamiliar calls group by sound, and discovery never sees a label. This pattern spans 9 recordists at 9 sites. Only now do we look at what the original observers wrote: mostly a cicada, *Indopurana cheeveeda*. It isn't even a bird, which is why a bird library had nothing like it." |
| 0:55–1:10 | **Challenge this finding.** Exclude the most frequent recordist and collapse repeated clips, then **Recompute**. The before/after appears; **Restore original** undoes it. (Optional: the same challenge on **P88** dissolves it.) | "Don't trust it — challenge it. The server re-clusters without that evidence. P130 persists with 7 independent recordists. Do the same to P88, where one recordist supplied 43 % of the events, and it dissolves. Nothing is saved, and it's fully reversible." |
| 1:10–1:25 | **Validation.** Headline metrics, the baseline table, then the amber *genuine failure* card. | "On a frozen test split of unseen recordists and held-out species, Canopy commits to fewer decisions than a closed-set classifier, but far more of them are right, and it shows calibrated confidence. Here's where it fails: a close relative of a library species, called as that species." |
| 1:25–1:30 | Back to **Field desk**. Mark the item **Needs field check**, then **Undo**. | "Canopy doesn't replace the ecologist. It decides where their next five minutes go." |

Fallbacks: if audio is blocked by the browser, click once on the page first. If the atlas is
slow on a small machine, use its **List** view, which has the same data and is keyboard-accessible.
