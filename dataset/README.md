# GOPT training data for Vietnamese learners

## Purpose

The GOPT scorer (`../README.md`) was trained only on speechocean762, whose learners are all Mandarin speakers. To score Vietnamese learners fairly, it needs Vietnamese recordings that **a teacher has marked**. These tools turn the recordings learners donate in the app ("Help improve Dygo's speech checker") into that training data, in three steps:

| Step | Command | What it does | Output (in the dataset folder) |
|---|---|---|---|
| 1. Export | `dataset/run.sh export` | Decrypts donated recordings, drops unusable ones, and lists what to label | `manifest.jsonl`, `rejected.jsonl`, `summary.txt`, `audio/` |
| 2a. Triage | `dataset/run.sh label --triage` | A quick keep / drop sort, so teachers only label clips worth it | `triage.json` |
| 2b. Clean up | `dataset/run.sh cleanup` | Deletes recordings we'll never use from the bucket and the database (dry run unless `--apply`) | `cleanup-log.jsonl` |
| 2c. Label | `dataset/run.sh label` | A web page where teachers mark every sound, word and clip | `labels/<teacher>/<clip>.json` |
| 3. Build | `dataset/run.sh build` | Averages the teachers' marks, splits by speaker, extracts features and writes GOPT's arrays | `scores_vn.json`, `agreement.txt`, `splits.json`; `../data/seq_data_vn/` |

Then fine-tune: `AM=vn LR=1e-4 INIT=exp/<best run>/models/best_audio_model.pth ./run_train.sh 3`.

The rules behind every choice (label scales, filters, splits) are in the project note `notes/gopt-vietnamese-dataset-spec.md`.

## Before you start

- The UAT stack is running (`docker compose up -d` in `com.dygoacademy.english`), including `rustfs` and `supabase-db`, and the speech image is built.
- `VOICE_DONATION_KEY` is in `com.dygoacademy.english/env-profiles/prod.env` (it already is when donation is on). `run.sh` reads it from there. Set `ENV_PROFILE=stg` to read `stg.env` instead.
- The dataset folder defaults to `~/dygo-datasets/vn`. Set `DYGO_DATASET_DIR` to change it. **Keep it out of git, iCloud, Dropbox and the project's shared files**: it holds learners' voices in clear.

Everything runs in Docker on this Mac. No new installs are needed on the Mac itself: the first run builds a small image (`dygo-gopt-dataset`) on top of the speech image.

## Step 1: export

```bash
cd ~/dygo/com.dydoacademy.gopt
dataset/run.sh export
```

For each recording in the `voice-donations` bucket, the export:
1. **Checks it may still be used.** The recording must still be listed in `voice_donations`, and its donor must not be waiting in `voice_donation_deletions`.
2. Decrypts the audio and metadata (AES-256-GCM, the backend's format) and saves a 16 kHz mono wav.
3. Looks up each word's phones in CMUdict, the same lexicon the live GOPT scorer uses.
4. **Splits long sentences.** GOPT takes at most 50 phones, so a longer sentence is cut into runs of whole words of 50 phones or fewer, at the word times the scorer returned. Each part is its own clip (`<id>-p1`, `<id>-p2`, with its own wav) and is filtered like any other.
5. Applies the filters below, drops **near duplicates** (the same learner and prompt with almost the same sound, e.g. one recording uploaded twice; the higher-priority one stays), then the caps: at most 2 attempts per learner per prompt, and 150 clips per learner.

Since 2026-10-12 the backend already filters at capture time (`docs/plans/Voice donation quality plan.md` in the english repo): it doesn't store clips that can't be labelled, keeps at most 2 per prompt and 20 a day per learner, keeps every clip the scorer was unsure about but only 1 in 5 clear passes and fails, and stops at 30 per prompt per region. Each recording records why it was kept; `summary.txt` counts them under "kept because".

| Left out as | When |
|---|---|
| `too_short` / `too_long` | under 0.5 s or over 20 s |
| `silent` | under 30% of the clip has voice |
| `clipped` | over 1% of samples at full volume |
| `noisy` | signal-to-noise under 10 dB |
| `wrong_prompt` | sentences only: over 70% of the words differ from the prompt (they read something else; a mispronounced word is kept) |
| `not_heard` | word checks the scorer marked "not heard" |
| `unknown_word` | a word CMUdict doesn't know (names, numbers) |
| `too_many_phones` | over 50 phones and the scorer's word times can't place the cuts (otherwise it's split, see 4.) |
| `near_duplicate` | almost the same sound as another attempt at the same prompt by the same learner |
| `repeat_attempt` / `speaker_cap` | the caps above |
| `unreadable` | can't be decrypted or decoded (wrong key, damaged file) |

The thresholds are in `FILTERS` at the top of `common.py`. `summary.txt` shows the counts by kind, region, device, hard sound and reason for leaving out.

Run it again whenever you like. It only fetches new recordings, and **it deletes the local copies of any recording that was withdrawn or expired**, so the folder never keeps a voice a learner asked to remove. Run it before every labelling round and before every build.

Each clip gets a `priority`. Clips where the scorer was unsure (a middle score, a word flagged, a wobbly syllable) or that contain Vietnamese problem sounds (/θ ð ʃ r/, final consonants, consonant clusters) come first, so the teachers' time goes where it helps most. The scorer's scores are used only for this ordering, never as labels.

## Step 2a: triage (quick sort)

```bash
dataset/run.sh label --triage    # then open http://localhost:8770
```

One clip at a time: it plays on its own, then **K** keeps it and **D** drops it (choose why: noise, says something else, no speech, not a learner). **Space** replays. Keep anything a teacher could label, mistakes included: mistakes are what the model needs. A teacher can sort a few hundred clips an hour.

Decisions go to `triage.json`. Dropped clips never appear on the labelling page, and the cleanup deletes them.

## Step 2b: clean up

```bash
dataset/run.sh cleanup           # dry run: shows what would be deleted, changes nothing
dataset/run.sh cleanup --apply   # deletes, after you type the number it shows
```

Deletes recordings we will never use, so we stop holding learners' voices for nothing:
- recordings the backend's capture rules wouldn't keep (the same rules, replayed over recordings stored before 2026-10-12; the 1-in-5 sample is chosen by the recording's id, so the dry run and `--apply` agree);
- recordings the export left out, except `unreadable` (perhaps the wrong key) and `speaker_cap` (still good, just not needed yet);
- recordings whose every part was dropped in triage.

A recording with any label is never deleted. Donors who asked for their recordings to be deleted are left to the backend's own job.

`--apply` deletes both encrypted files and the `voice_donations` row, removes the local copies, logs each deletion (key and reason, no audio, no text) to `cleanup-log.jsonl`, and fills `text_norm`, `region` and `kept_reason` on the recordings it keeps, so the backend's caps count them. **Deletion can't be undone**: read the dry run first. It needs migration `20261012_voice_donation_quality.sql` applied. Run `export` again afterwards.

Order before each labelling round: `export` → `label --triage` → `cleanup` → `cleanup --apply` → `export` → `label`.

## Step 2c: label

```bash
dataset/run.sh label            # then open http://localhost:8770
```

Each teacher types a short name (e.g. `co-lan`) and starts. For each clip:
- **Space** plays it. **Play slower** plays at 70% speed.
- Every sound starts green (2 = correct). Tap a sound to change it to amber (1 = accented but understandable) or red (0 = wrong or missing). From the keyboard, **0 / 1 / 2** mark the underlined sound and move to the next one.
- For an amber or red sound, choose what was said instead (e.g. /t/ for /θ/, or "nothing" for a dropped ending). GOPT doesn't train on this, but later it can tell learners *what* went wrong.
- Word accuracy and total follow the sounds automatically, and the clip scores follow the words. Type a number to override any of them. Stress is 10 when right, 5 when wrong.
- **Enter** saves and moves to the next clip. **Can't be labelled** is for noise, the wrong text or no speech. **Skip for now** leaves the clip for later.
- The marking rules ("How to mark") are at the bottom of the page. Ask every teacher to read them once.

Every label saves straight away, so it's safe to close the page or stop the server (Ctrl+C) at any time.

**Double-checking.** A fixed 20% of clips go to a second teacher as well, so step 3 can measure agreement. Second opinions come first in each teacher's queue. Change the share with `dataset/run.sh label --double 0.3`.

**Several teachers.** Teachers can take turns on this Mac. The page only listens on this Mac (127.0.0.1) because it plays real learners' voices. Don't open it to the network unless everyone on it is trusted.

The page never shows the scorer's own score, so teachers mark what they hear rather than what the app said.

## Step 3: build

```bash
dataset/run.sh export        # first, so withdrawn recordings drop out
dataset/run.sh build         # Vietnamese only; evaluates on the val speakers
```

The build:
1. **Merges the labels.** Each clip's marks are averaged across its teachers into speechocean762's format (`scores_vn.json`). Clips that every teacher marked unusable are dropped.
2. **Reports agreement** in `agreement.txt`: phone kappa, word accuracy correlation and clip total correlation between two teachers. Aim for kappa above 0.6 and correlation above 0.7. If agreement is low, go through some clips together and re-label before training, because the model can't learn to be more consistent than its teachers.
3. **Splits by speaker**: 70% train, 15% val, 15% test, balanced within each region. A learner's clips never appear in two splits. **A speaker's split never changes once made** (`splits.json`), so the test set stays frozen as more data arrives. Don't edit or delete `splits.json`.
4. **Extracts features** with the scorer's own wav2vec2 model and GOPT feature code (`docker/speech/app/gopt_scorer.py`), so training and live scoring see the same numbers. Features are cached in `features/`, so a rebuild only processes new clips.
5. **Writes `../data/seq_data_vn/`**:
   - `tr_*`: the Vietnamese train clips.
   - `te_*`: the Vietnamese **val** clips. `traintest.py` picks the best epoch on `te`, so it never sees the test set.
   - `norm.json` and `meta.json` (what went in: counts, agreement, manifest hash, consent versions, filters).

Options:

| Option | Use |
|---|---|
| `--with-so762` | Add speechocean762's 2,500 training clips to `tr` and train on both together. Use it with `--vn-repeat 2` or `3` so the Vietnamese clips aren't drowned out. |
| `--vn-repeat N` | Repeat the Vietnamese training clips N times. |
| `--final` | Put the frozen **test** speakers in `te_*`. Use it **once**, for the final report of a model you've already chosen on val. |
| `--name X` | Write `data/seq_data_X/` (train with `AM=X`). Useful to keep variants side by side. |

## Train and compare

Two ways to train. Try both and keep whichever scores better on val:

```bash
# A. Fine-tune the speechocean762 model on Vietnamese clips (lower learning rate)
dataset/run.sh build
AM=vn LR=1e-4 INIT=exp/gopt-1e-3-3-1-25-24-gopt-wav2vec2-br-0/models/best_audio_model.pth ./run_train.sh 3

# B. Train from scratch on both together
dataset/run.sh build --with-so762 --vn-repeat 2 --name vnmix
AM=vnmix ./run_train.sh 3
```

Each run writes `exp/.../result.csv`. Compare the val numbers (phone, word and utterance PCC). When you've chosen a model, build with `--final`, train it once the same way, and report its test numbers. That is the honest number to quote.

To use the chosen model in the app, copy its `models/best_audio_model.pth` to `com.dygoacademy.english/docker/speech/app/data/gopt/gopt_wav2vec2.pth`, then rebuild **both** scorers: `docker compose up -d --build speech speech-2`. (Every build reuses the speechocean762 model's `norm.json`, so the app's normalisation stays the same.)

## How much to label

| Round | Clips | Speakers | Why |
|---|---|---|---|
| v1 | about 2,000 | 40+ | enough to fine-tune and see whether Vietnamese scores improve |
| v2 | about 5,000 | 80+ | a stable model and a trustworthy test set |

Aim for roughly a third of speakers each from the north, centre and south, a mix of levels, and **20–30% of words with a real mistake**. A set that is almost all correct teaches the model to say "fine". Label sentences too, not only single words. Otherwise GOPT never learns fluency and completeness.

## Privacy rules

- Recordings stay on this Mac. Nothing here uploads anything.
- Run `export` before each labelling round and each build, so withdrawals and the 3-year expiry are applied.
- A trained model doesn't contain recordings, but `features/` and `data/seq_data_*` are derived from them. If a donor withdraws, the next `export` + `build` drops their clips from the arrays. Retrain to remove their influence from the model.
- Don't copy the dataset folder anywhere else, and never commit it.

## Files

| File | What |
|---|---|
| `run.sh` | Runs everything in Docker; reads the keys from the app's env files |
| `export_donations.py` | Step 1 |
| `label_server.py`, `label.html`, `triage.html` | Steps 2a and 2c (standard library only) |
| `cleanup_donations.py` | Step 2b |
| `build_gopt_data.py` | Step 3 |
| `common.py` | Shared rules: decryption, quality, filters, priority, sentence splitting, near duplicates, the capture rules (kept in step with the backend's `donation-policy.ts`), speaker splits, label merging, GOPT arrays |
| `test_common.py` | Tests (`dataset/run.sh test`), including an end-to-end run on synthetic clips |
| `Dockerfile` | Speech image + boto3, cryptography, psycopg |

Two small changes outside this folder support fine-tuning:
- `src/traintest.py`: `--init-model` (start from trained weights) and any `--am` with a `data/seq_data_<am>/norm.json`.
- `run_train.sh`: the `LR`, `EPOCHS`, `INIT` and `TAG` env vars.

## Troubleshooting

| Message | Fix |
|---|---|
| `speech image ... not found` | `docker compose build speech` in `com.dygoacademy.english` |
| `VOICE_DONATION_KEY not found` | Add it to `env-profiles/prod.env`, or `export VOICE_DONATION_KEY=...` before `run.sh` |
| `network ... not found` | The compose stack isn't up, or has another name: `DYGO_NETWORK=<name> dataset/run.sh export` (`docker network ls`) |
| many `unreadable` | Wrong key (e.g. the stg key for prod recordings) |
| `no clips: run export_donations.py first` | Run `export` before `label` |
| `no labelled clips in the val split yet` | Label clips from more speakers; a split needs speakers in it |
| Port 8770 busy | `PORT=8771 dataset/run.sh label` |
