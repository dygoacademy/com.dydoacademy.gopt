"""Step 3: labelled clips → GOPT training arrays.

  python build_gopt_data.py --work /work [--name vn] [--with-so762] [--vn-repeat 2] [--final]

  1. merges each clip's labels (average of the raters) into speechocean762's
     format: work/scores_vn.json, and reports rater agreement: work/agreement.txt;
  2. splits speakers 70/15/15 into train / val / test per region; the split of a
     speaker never changes once made (work/splits.json), so the test set stays frozen;
  3. extracts the 84 features per phone with the scorer's own wav2vec2 + GOPT
     feature code (cached in work/features/);
  4. writes ../data/seq_data_<name>/ in GOPT's layout, ready for
     `AM=<name> ./run_train.sh`:
        tr_* = Vietnamese train (+ speechocean762 train with --with-so762)
        te_* = Vietnamese val, which picks the best epoch;
               with --final, the frozen Vietnamese test set instead
     plus norm.json (the speechocean762 model's, so fine-tuning starts from the
     same scale) and meta.json (what went in).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

MAX = common.MAX_PHONES


def load_labels(work: str, items: dict) -> dict[str, list[dict]]:
    by_utt: dict[str, list[dict]] = defaultdict(list)
    root = os.path.join(work, "labels")
    for rater in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        for f in sorted(os.listdir(os.path.join(root, rater))):
            if f.endswith(".json") and f[:-5] in items:
                by_utt[f[:-5]].append(json.load(open(os.path.join(root, rater, f), encoding="utf-8")))
    return by_utt


def make_featurizer(speech_app: str):
    """(audio, phones) → ((n, 84) features, aligned?) with the scorer's model and code."""
    sys.path.insert(0, speech_app)
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    from app.gopt_scorer import Gopt

    name = os.environ.get("PHONEME_MODEL", "facebook/wav2vec2-lv-60-espeak-cv-ft")
    torch.set_num_threads(int(os.environ.get("MODEL_THREADS", "3")))
    proc = Wav2Vec2Processor.from_pretrained(name)
    model = Wav2Vec2ForCTC.from_pretrained(name).eval()
    gopt = Gopt(proc.tokenizer.get_vocab(), proc.tokenizer.pad_token_id)

    def run(audio: np.ndarray, phones: list[str]):
        inp = proc(audio, sampling_rate=common.RATE, return_tensors="pt")
        with torch.inference_mode():
            lp = model(inp.input_values).logits.log_softmax(-1)[0]
        return gopt.features(lp, phones)

    return run


def build(args, featurize=None) -> dict:
    from export_donations import read_wav

    work = args.work
    items = {r["utt_id"]: r for r in common.read_jsonl(os.path.join(work, "manifest.jsonl"))}
    by_utt = load_labels(work, items)

    # 1. merge + agreement
    merged = {u: m for u in sorted(by_utt) if (m := common.merge_labels(items[u], by_utt[u]))}
    unusable = sum(1 for u in by_utt if u not in merged)
    with open(os.path.join(work, "scores_vn.json"), "w", encoding="utf-8") as fh:
        json.dump(merged, fh, ensure_ascii=False, indent=1)
    agree = common.agreement(items, by_utt)
    fmt = lambda x: "n/a" if x != x else f"{x:.2f}"  # noqa: E731 - NaN check
    agree_txt = (
        f"double-labelled clips: {agree['clips']}\n"
        f"phone marks (0/1/2), Cohen's kappa: {fmt(agree['phone_kappa'])}\n"
        f"word accuracy, PCC between raters: {fmt(agree['word_accuracy_pcc'])}\n"
        f"clip total, PCC between raters: {fmt(agree['utterance_total_pcc'])}\n"
        "Rough guide: kappa above 0.6 and PCC above 0.7 is good; below 0.4 / 0.5, align the raters before training.\n"
    )
    open(os.path.join(work, "agreement.txt"), "w").write(agree_txt)

    # 2. speaker splits (frozen once made)
    split_path = os.path.join(work, "splits.json")
    existing = json.load(open(split_path)) if os.path.exists(split_path) else {}
    speakers = {items[u]["speaker"]: items[u]["region"] for u in merged}
    splits = common.assign_splits(speakers, existing)
    json.dump(splits, open(split_path, "w"), indent=1, sort_keys=True)

    # 3. features (cached per clip and phone list)
    phone_index = json.load(open(os.path.join(args.speech_app, "app", "data", "gopt", "phone_index.json")))
    feat_dir = os.path.join(work, "features")
    os.makedirs(feat_dir, exist_ok=True)
    rows: dict[str, list[tuple]] = defaultdict(list)
    skipped = Counter()
    for u, score in merged.items():
        try:
            phn, word, utt, phones = common.to_gopt_labels(score, phone_index)
        except (ValueError, KeyError):
            skipped["bad_phones"] += 1
            continue
        tag = hashlib.sha1(" ".join(phones).encode()).hexdigest()[:10]
        cache = os.path.join(feat_dir, f"{u}.{tag}.npy")
        if os.path.exists(cache):
            feats = np.load(cache)
        else:
            if featurize is None:
                featurize = make_featurizer(args.speech_app)
            feats, ok = featurize(read_wav(os.path.join(work, items[u]["audio"])), phones)
            if not ok:
                skipped["unaligned"] += 1
                continue
            np.save(cache, feats)
        f50 = np.zeros((MAX, 84), np.float32)
        f50[: len(phones)] = feats
        rows[splits[items[u]["speaker"]]].append((f50, phn, word, utt))

    # 4. GOPT arrays
    out = os.path.join(args.gopt_dir, "data", f"seq_data_{args.name}")
    os.makedirs(out, exist_ok=True)

    def stack(rs):
        if not rs:
            return np.zeros((0, MAX, 84)), np.zeros((0, MAX, 2)), np.zeros((0, MAX, 4)), np.zeros((0, 5))
        return tuple(np.stack(x) for x in zip(*rs))

    train = list(rows["train"]) * max(1, args.vn_repeat)
    eval_split = "test" if args.final else "val"
    parts = {"tr": stack(train), "te": stack(rows[eval_split])}
    so762 = 0
    if args.with_so762:
        src = os.path.join(args.gopt_dir, "data", "seq_data_wav2vec2")
        extra = [np.load(os.path.join(src, f"tr_{k}.npy")) for k in ("feat", "label_phn", "label_word", "label_utt")]
        so762 = len(extra[0])
        parts["tr"] = tuple(np.concatenate([e, p]) for e, p in zip(extra, parts["tr"]))
    for prefix, (feat, phn, word, utt) in parts.items():
        np.save(os.path.join(out, f"{prefix}_feat.npy"), feat)
        np.save(os.path.join(out, f"{prefix}_label_phn.npy"), phn)
        np.save(os.path.join(out, f"{prefix}_label_word.npy"), word)
        np.save(os.path.join(out, f"{prefix}_label_utt.npy"), utt)
    norm_src = os.path.join(args.gopt_dir, "data", "seq_data_wav2vec2", "norm.json")
    if os.path.exists(norm_src):
        shutil.copy(norm_src, os.path.join(out, "norm.json"))
    else:  # no speechocean762 model yet: normalise with this training set
        valid = parts["tr"][0][parts["tr"][0][:, :, 0] != 0]
        json.dump({"mean": float(valid.mean()), "std": float(valid.std())}, open(os.path.join(out, "norm.json"), "w"))

    manifest_hash = hashlib.sha256(open(os.path.join(work, "manifest.jsonl"), "rb").read()).hexdigest()[:12]
    meta = {
        "name": args.name,
        "eval_split": eval_split,
        "clips_labelled": len(by_utt),
        "clips_unusable": unusable,
        "clips_used": {k: len(v) for k, v in rows.items()},
        "speakers": dict(Counter(splits[s] for s in speakers)),
        "vn_repeat": args.vn_repeat,
        "speechocean762_train_clips": so762,
        "skipped": dict(skipped),
        "agreement": agree,
        "manifest_sha256_12": manifest_hash,
        "consent_versions": sorted({str(items[u].get("consent_version")) for u in merged}),
        "filters": common.FILTERS,
    }
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(agree_txt)
    print(json.dumps({k: meta[k] for k in ("clips_labelled", "clips_unusable", "clips_used", "speakers", "skipped")}, indent=1))
    print(f"wrote {out}  (train {len(parts['tr'][0])} rows, eval on {eval_split}: {len(parts['te'][0])} rows)")
    if len(parts["te"][0]) == 0:
        print(f"! no labelled clips in the {eval_split} split yet: label clips from more speakers before training")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--name", default="vn", help="output folder data/seq_data_<name> and the AM name for run_train.sh")
    ap.add_argument("--gopt-dir", default=os.environ.get("GOPT_DIR", "/gopt"))
    ap.add_argument("--speech-app", default=os.environ.get("SPEECH_APP", "/srv"))
    ap.add_argument("--with-so762", action="store_true", help="add speechocean762's training clips (train both together)")
    ap.add_argument("--vn-repeat", type=int, default=1, help="repeat the Vietnamese training clips N times (with --with-so762, try 2–3)")
    ap.add_argument("--final", action="store_true", help="evaluate on the frozen test set (only for the final report)")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
