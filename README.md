# com.dydoacademy.gopt

Trains and evaluates GOPT (Gong et al., ICASSP 2022) on speechocean762 to compare a
learner-trained pronunciation scorer against the Dygo speech scorer
(`com.dygoacademy.english/docker/speech`).

- `src/`, `pretrained_models/`, `LICENSE`, `requirements.txt`: unchanged copy of
  https://github.com/YuanGongND/gopt (BSD licence, see `LICENSE`).
- `data/`: GOPT's pre-extracted Kaldi GOP features (`data.zip`, not in git). See `data/README.md`.
- `run_train.sh`: trains in a CPU-limited Docker container (3 CPUs, 4 GB).
- `benchmark/`: Dygo scorer baseline on 500 speechocean762 test utterances
  (every 5th, `subset.txt`): word-level PCC 0.315, utterance-level PCC 0.544 (total),
  mispronounced-word AUC 0.81, 21% of words flagged `unclear` vs 7.7% human-mispronounced.
  `dygo_eval.py` produces `dygo_out.json`; `report.py` scores it against the human labels.

## Vietnamese learners (2026-10-11)

`dataset/` turns recordings donated in the app into labelled Vietnamese training data: export (decrypt + clean),
a labelling page for teachers, and a builder that writes `data/seq_data_vn/` for fine-tuning
(`AM=vn LR=1e-4 INIT=exp/<run>/models/best_audio_model.pth ./run_train.sh 3`). See `dataset/README.md`.
`src/traintest.py` (`--init-model`, any `--am` with a `norm.json`) and `run_train.sh` (`LR`, `EPOCHS`, `INIT`, `TAG`)
were changed for this; the rest of `src/` is still GOPT's original code.

## Next
1. Put `data.zip` contents in `data/`.
2. `./run_train.sh` (add a number for more seeds).
3. Map GOPT's test outputs to the 500-utterance subset and compare with the baseline above.

GOPT's features come from a Librispeech Kaldi model, not Dygo's wav2vec2 pipeline: the
comparison shows what a learner-trained scorer can reach, not a drop-in replacement.

## Results (2026-10-11, 1 seed, 100 epochs, CPU, `./run_train.sh 1`)

Same 500 speechocean762 test utterances (3,198 words); human labels from `benchmark/speechocean762/scores.json`.
Reproduce: `python benchmark/compare.py exp/gopt-1e-3-3-1-25-24-gopt-librispeech-br-0` (in the speech image).

| Measure | Dygo scorer | GOPT |
|---|---|---|
| Word accuracy PCC | 0.315 | 0.511 |
| Utterance PCC (total vs human accuracy) | 0.544 | 0.722 (accuracy) / 0.745 (total) |
| Mispronounced-word AUC (human acc <= 5, 245 words) | 0.807 | 0.871 |
| Phone PCC (full 2,500 test utts) | n/a | 0.608 |

Caveats: GOPT's best epoch is picked on the test set (the original protocol, no validation split) and
there is one seed, so expect a small optimistic bias. GOPT's inputs are Kaldi GOP features from a Librispeech
model, so it is not a drop-in replacement for the wav2vec2 pipeline.

## Results with Dygo's wav2vec2 features (2026-10-11, 1 seed, 100 epochs)

`wav2vec2/extract_feats.py` builds 84-dim per-phone features (LPP/LPR over 39 phone classes + GOP, duration, blank,
confidence) from `facebook/wav2vec2-lv-60-espeak-cv-ft` with CTC forced alignment of the dataset's phones, laid out
like GOPT's Kaldi features so the labels and model are reused (`AM=wav2vec2 ./run_train.sh 1`).
Extraction: 5,000 utterances, ~1.3 s each on 3 CPUs (~1.5 h), 0 alignment failures.

Same 500 test utterances (3,198 words):

| Measure | Dygo scorer today | GOPT on Kaldi features | GOPT on wav2vec2 features |
|---|---|---|---|
| Word accuracy PCC | 0.315 | 0.511 | **0.551** |
| Utterance PCC (accuracy / total) | 0.544 (total) | 0.722 / 0.745 | 0.734 / **0.766** |
| Mispronounced-word AUC | 0.807 | 0.871 | **0.894** |
| Phone PCC (all 2,500 test utts) | n/a | 0.608 | **0.650** (best epoch) |

Correction (same day): the first version of `benchmark/compare.py` mapped GOPT's word rows with wav.scp order; GOPT's rows follow the Kaldi key order (they differ after the first 100 utterances), so its 500-utterance word-level numbers (0.563 / 0.626 / AUC 0.889 / 0.900) were computed on the wrong words. The table above is recomputed by utterance ID; utterance-level and full-2,500 numbers were never affected.

Caveats: best epoch chosen on the test set (original GOPT protocol), one seed; speakers are all Mandarin-accented
(no Vietnamese data); the phones come from the dataset's lexicon. In production the expected phones must come from
the sentence (CMUdict -> ARPAbet, or a map from espeak IPA to the 39 classes), and the model should be re-trained on
Vietnamese-accented recordings with human scores before it is trusted for them.
