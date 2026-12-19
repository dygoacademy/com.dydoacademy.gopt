# GOPT training data for Vietnamese learners: dataset spec

Written 2026-10-11 from `com.dydoacademy.gopt` (README, `wav2vec2/extract_feats.py`) and the voice donation module (`com.dygoacademy.backend/src/modules/voice-donation`, migration `20261011_voice_donation.sql`).

## Where we are

- GOPT trained on speechocean762 using Dygo's own wav2vec2 features already beats today's scorer on the same 500 test clips: word PCC 0.551 vs 0.315, utterance PCC 0.766 vs 0.544, and mispronounced-word AUC 0.894 vs 0.807.
- All of those speakers are Mandarin-accented. Before GOPT can be trusted for Vietnamese learners, it needs Vietnamese clips scored by a person.
- Voice donations already keep exactly the raw material: an encrypted audio file plus JSON with the prompt, `target_ipa`, the scorer's reply, device and region (north / central / south), under a random donor code.
- What's missing is **the human labels**. The scorer's own `scores` must never be used as training labels: GOPT would only learn to copy today's scorer, mistakes included.

## 1. One row per clip (the manifest)

Keep one `manifest.jsonl` per dataset version, on the Mac only and outside git:

| Field | Source | Notes |
|---|---|---|
| `utt_id` | object key prefix | stable id |
| `speaker` | `donor_code` | used for the speaker splits below; never an account id |
| `region` | `voice_donors.region` | north / central / south / elsewhere / null |
| `device` | donation JSON | phone / tablet / desktop |
| `kind` | `voice_donations.kind` | sentence / word |
| `text` | donation JSON | the prompt |
| `phones` | CMUdict → ARPAbet (39 classes, stress removed), or IPA → ARPAbet map for `target_ipa` | must use the same phone set as speechocean762 so the two datasets can be pooled |
| `audio` | decrypted 16 kHz mono wav | |
| `duration_s`, `snr_db`, `voiced_ratio`, `clipped` | computed | used by the filters in section 3 |
| `labels` | human raters | see section 2 |
| `consent_version` | `voice_donation_consents.text_version` | so a later consent change can filter rows |

## 2. Labels, using the same scheme as speechocean762

Use exactly speechocean762's scales so the two datasets mix with no conversion:

- **Phone**: 2 = correct, 1 = accented but OK, 0 = wrong or missing. Also note the phone actually said when it's wrong (e.g. /t/ for /θ/). GOPT doesn't need it, but it's what lets the app say *what* went wrong.
- **Word**: accuracy 0–10, stress 5 or 10, total 0–10.
- **Sentence**: accuracy, completeness, fluency, prosody and total, each 0–10. Single-word clips get accuracy and total only.

Quality rules:
- Write a one-page rater guide with audio examples, especially for the Vietnamese cases: a dropped final consonant is 0, an unreleased final stop that is audible is 1 or 2, and a missing -s or -ed is 0.
- 2 raters on at least 20% of clips. Measure agreement (phone kappa, word PCC) and resolve disagreements. If two raters only reach about 0.6 PCC with each other, the model can't do much better, so that number is your ceiling.
- Use the average of the raters as the label, as speechocean762 does.

## 3. Cleaning filters (drop or set aside before labelling)

- Audio that won't decode, or is under 0.5 s or over 20 s.
- Silent or off-task clips: voiced ratio under about 30%, or no speech detected.
- Heavy noise or clipping: SNR under about 10 dB, or more than 1% of samples clipped.
- **Wrong prompt**: the learner read something else entirely (Whisper word error rate against the prompt above about 0.7). Keep high but not total mismatch, because those are the real mistakes we want.
- Forced alignment failure in `extract_feats.py`.
- More than 50 phones (GOPT pads every utterance to 50). Split or drop longer sentences.
- Repeats: keep at most 2 attempts per speaker per prompt, and cap each speaker at about 150 clips so a few heavy users don't dominate.
- Donor codes in `voice_donation_deletions`: rebuild the manifest from scratch for every version so deleted donors drop out.

## 4. What to choose for labelling

Labelling is the expensive part, so choose clips on purpose:
- **Cover the Vietnamese error sounds**: final /t d k s z/, -s and -ed, /θ ð ʃ ʒ r/, /l/ vs /n/, consonant clusters (str-, -sts), and vowel length (ship / sheep, full / fool).
- **Balance**: roughly a third north, central and south; a mix of levels; at least 40 speakers for v1.
- **Enough errors**: aim for 20–30% of words containing a real mistake. A set that is almost all correct teaches the model to say "fine".
- **Active selection**: from the pool, label first the clips where today's scorer and GOPT disagree most, or where GOPT is least sure.

Sizes:
- v1: about 2,000 utterances from 40+ Vietnamese speakers.
- v2: about 5,000.
- At the current flag rate, single-word clips make up most of the pool. Label sentences too, otherwise GOPT never learns sentence-level fluency and completeness.

## 5. Splits

- **Split by speaker**, never by clip. One donor's clips all go to one split, otherwise the score measures how well GOPT remembers that voice.
- Train 70% / validation 15% / test 15% of speakers, stratified by region and level.
- **Pick the best epoch on validation, not on test.** Today's `run_train.sh` picks the best epoch on the test set (the original GOPT protocol), which inflates the results. Fix this before comparing.
- Freeze the Vietnamese test set (about 300 utterances from 10+ speakers). Never train on it, and report every model against it with the same `benchmark/compare.py` measures.

## 6. Training mix

1. Pre-train on speechocean762 (all 5,000 clips) with the wav2vec2 features, as already done.
2. Fine-tune on the Vietnamese train split with a lower learning rate (for example 1e-4 instead of 1e-3).
   - Or train on both together with Vietnamese clips repeated 2–3×.
   - Try both and keep whichever scores better on the Vietnamese validation set.
3. Run 3 seeds and report the mean, because one seed is noisy at this size.

## 7. Versioning and privacy

- Name each dataset `vn-v1`, `vn-v2`… with the manifest's hash, the filter settings, the rater guide version and the consent text version.
- Decrypt only on the Mac, and keep features and wavs outside git and outside `/mnt/project-files`.
- Before training, rebuild from the bucket so recordings that were withdrawn or are older than 3 years are gone.
