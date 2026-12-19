"""Pure helpers shared by the dataset tools (no models, no network): decryption,
audio quality, filters, priorities, speaker splits, label merging and the
conversion to GOPT's arrays. Unit-tested in test_common.py.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict

import numpy as np

RATE = 16000
MAX_PHONES = 50  # GOPT's sequence length

# ── decryption (voice-donation.crypto.ts: "DYV1" | 12-byte IV | 16-byte tag | ciphertext) ──
MAGIC = b"DYV1"
IV_BYTES, TAG_BYTES = 12, 16


def parse_key(b64: str | None) -> bytes:
    import base64

    key = base64.b64decode((b64 or "").strip() or b"")
    if len(key) != 32:
        raise ValueError("VOICE_DONATION_KEY must be 32 bytes, base64")
    return key


def decrypt(sealed: bytes, key: bytes) -> bytes:
    """AES-256-GCM, same layout as the backend. Raises on a wrong key or a changed file."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if len(sealed) < len(MAGIC) + IV_BYTES + TAG_BYTES or sealed[:4] != MAGIC:
        raise ValueError("not a donated recording")
    iv = sealed[4 : 4 + IV_BYTES]
    tag = sealed[4 + IV_BYTES : 4 + IV_BYTES + TAG_BYTES]
    body = sealed[4 + IV_BYTES + TAG_BYTES :]
    return AESGCM(key).decrypt(iv, body + tag, None)  # cryptography wants the tag at the end


def encrypt(plain: bytes, key: bytes) -> bytes:
    """Only for tests and sample data (the backend encrypts the real ones)."""
    import os

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    iv = os.urandom(IV_BYTES)
    out = AESGCM(key).encrypt(iv, plain, None)
    return MAGIC + iv + out[-TAG_BYTES:] + out[:-TAG_BYTES]


# ── audio quality ─────────────────────────────────────────────────────────
def quality(audio: np.ndarray, rate: int = RATE) -> dict:
    """duration_s, voiced_ratio (10 ms frames over −40 dBFS, as the scorer),
    clipped (share of samples at full scale), snr_db (loud frames vs quiet frames)."""
    frame = rate // 100
    n = len(audio) // frame
    dur = len(audio) / rate
    if n == 0:
        return {"duration_s": round(dur, 2), "voiced_ratio": 0.0, "clipped": 0.0, "snr_db": 0.0}
    rms = np.sqrt((audio[: n * frame].astype(np.float64).reshape(n, frame) ** 2).mean(axis=1))
    energy = np.sort(rms**2)
    quiet = energy[: max(1, n // 10)].mean()
    loud = energy[n // 2 :].mean() if n > 1 else energy.mean()
    snr = 10 * math.log10((loud + 1e-12) / (quiet + 1e-12))
    return {
        "duration_s": round(dur, 2),
        "voiced_ratio": round(float((rms > 0.01).mean()), 3),
        "clipped": round(float((np.abs(audio) >= 0.999).mean()), 4),
        "snr_db": round(min(snr, 99.0), 1),
    }


# ── filters ───────────────────────────────────────────────────────────────
FILTERS = {
    "min_duration_s": 0.5,
    "max_duration_s": 20.0,
    "min_voiced_ratio": 0.3,
    "max_clipped": 0.01,
    "min_snr_db": 10.0,
    "max_prompt_wer": 0.7,  # sentences only: the learner read something else entirely
    "max_attempts_per_prompt": 2,
    "max_clips_per_speaker": 150,
}


def words_of(text: str) -> list[str]:
    return [w for w in re.sub(r"[^a-z0-9' ]+", " ", (text or "").lower().replace("’", "'")).split() if w.strip("'")]


def wer(ref: str, hyp: str) -> float:
    """Word error rate of `hyp` against `ref` (edit distance / reference words)."""
    r, h = words_of(ref), words_of(hyp)
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def reject_reason(meta: dict, q: dict, n_phones: int, unknown: list[str], f: dict = FILTERS) -> str | None:
    """Why a clip can't be used (None = keep). Order: audio first, then content."""
    if q["duration_s"] < f["min_duration_s"]:
        return "too_short"
    if q["duration_s"] > f["max_duration_s"]:
        return "too_long"
    if q["voiced_ratio"] < f["min_voiced_ratio"]:
        return "silent"
    if q["clipped"] > f["max_clipped"]:
        return "clipped"
    if q["snr_db"] < f["min_snr_db"]:
        return "noisy"
    scores = meta.get("scores") or {}
    if meta.get("kind") == "word" and scores.get("status") == "not_heard":
        return "not_heard"
    if meta.get("kind") == "sentence" and "heard_text" in scores:
        if wer(meta.get("text", ""), scores.get("heard_text") or "") > f["max_prompt_wer"]:
            return "wrong_prompt"
    if unknown:
        return "unknown_word"
    if n_phones == 0:
        return "no_phones"
    if n_phones > MAX_PHONES:
        return "too_many_phones"
    return None


# ── what to label first ───────────────────────────────────────────────────
# Sounds Vietnamese learners find hard (dataset spec §4).
HARD_PHONES = {"TH", "DH", "SH", "ZH", "R", "CH", "JH", "Z", "V"}
FINAL_HARD = {"T", "D", "K", "G", "S", "Z", "P", "B", "V", "CH", "JH", "SH", "TH", "DH", "L"}


def _vowel(p: str) -> bool:
    return p[0] in "AEIOU"  # ARPAbet vowels all start with a vowel letter


def hard_sounds(words: list[dict]) -> list[str]:
    """Tags for the Vietnamese problem sounds a clip contains."""
    tags: set[str] = set()
    for w in words:
        ph = [p.rstrip("012") for p in w["phones"]]
        tags |= {p for p in ph if p in HARD_PHONES}
        if ph and ph[-1] in FINAL_HARD:
            tags.add("final_" + ph[-1])
        if len(ph) >= 2 and ph[-1] in ("S", "Z", "T", "D") and not _vowel(ph[-2]):
            tags.add("cluster_end")
        if len(ph) >= 2 and not _vowel(ph[0]) and not _vowel(ph[1]):
            tags.add("cluster_start")
    return sorted(tags)


def priority(meta: dict, tags: list[str]) -> float:
    """Higher = label sooner. Clips the scorer was unsure about and clips with
    hard sounds first; clean passes later (we still need some, so they're not 0)."""
    s = meta.get("scores") or {}
    total = s.get("total")
    p = 1.0
    if isinstance(total, (int, float)):
        p += 2.0 if 40 <= total <= 85 else 0.5  # middle scores are where the scorer is least sure
    statuses = [w.get("status") for w in s.get("words", []) or [] if isinstance(w, dict)]
    if any(st not in (None, "ok") for st in statuses) or s.get("status") == "other_word":
        p += 1.5
    if any(sy.get("wobbly") for sy in s.get("syllables", []) or [] if isinstance(sy, dict)):
        p += 1.0
    p += min(len(tags), 4) * 0.5
    if meta.get("kind") == "sentence":
        p += 0.5  # sentences teach fluency / completeness; single words dominate the pool
    return round(p, 2)


def cap_clips(rows: list[dict], f: dict = FILTERS) -> tuple[list[dict], list[dict]]:
    """At most N attempts per speaker per prompt (earliest kept) and M clips per
    speaker (highest priority kept). Returns (kept, dropped with reason)."""
    kept, dropped = [], []
    seen: dict[tuple[str, str], int] = defaultdict(int)
    for r in sorted(rows, key=lambda r: r["created_at"]):
        k = (r["speaker"], " ".join(words_of(r["text"])))
        seen[k] += 1
        if seen[k] > f["max_attempts_per_prompt"]:
            dropped.append({**r, "reason": "repeat_attempt"})
        else:
            kept.append(r)
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for r in kept:
        by_spk[r["speaker"]].append(r)
    out = []
    for rs in by_spk.values():
        rs.sort(key=lambda r: (-r["priority"], r["created_at"]))
        out += rs[: f["max_clips_per_speaker"]]
        dropped += [{**r, "reason": "speaker_cap"} for r in rs[f["max_clips_per_speaker"] :]]
    out.sort(key=lambda r: r["created_at"])
    return out, dropped


# ── long sentences: split at word boundaries ─────────────────────────────
CHUNK_PAD_S = 0.15  # silence kept around a chunk, never past the middle of the gap to the next word


def chunk_words(words: list[dict], scorer_words: list[dict] | None, max_phones: int = MAX_PHONES) -> list[dict] | None:
    """Split a sentence over GOPT's 50-phone limit into runs of whole words of
    at most `max_phones` phones each, cut at the word times the scorer
    returned. [{"first", "last" (word indexes, inclusive), "start", "end" (s)}];
    None when the scorer's words don't line up with ours or a cut word has no time."""
    sw = [w for w in (scorer_words or []) if isinstance(w, dict)]
    if len(sw) != len(words):
        return None
    for ours, theirs in zip(words, sw):
        if words_of(ours["text"]) != words_of(theirs.get("text", "")):
            return None
    runs, cur, n = [], [], 0
    for i, w in enumerate(words):
        k = len(w["phones"])
        if k > max_phones:
            return None
        if cur and n + k > max_phones:
            runs.append(cur)
            cur, n = [], 0
        cur.append(i)
        n += k
    if cur:
        runs.append(cur)
    out = []
    for r in runs:
        a, b = r[0], r[-1]
        t0, t1 = sw[a].get("start"), sw[b].get("end")
        if not isinstance(t0, (int, float)) or not isinstance(t1, (int, float)) or t1 <= t0:
            return None
        prev_end = sw[a - 1].get("end") if a > 0 else None
        next_start = sw[b + 1].get("start") if b + 1 < len(sw) else None
        lo = max(t0 - CHUNK_PAD_S, (prev_end + t0) / 2 if isinstance(prev_end, (int, float)) else 0.0)
        hi = t1 + CHUNK_PAD_S
        if isinstance(next_start, (int, float)):
            hi = min(hi, (t1 + next_start) / 2)
        out.append({"first": a, "last": b, "start": round(max(lo, 0.0), 3), "end": round(hi, 3)})
    return out


# ── near duplicates (the same recording uploaded twice, or a near-identical retry) ──
def envelope(audio: np.ndarray, rate: int = RATE) -> np.ndarray:
    """Loudness per 10 ms frame, the clip's rough fingerprint."""
    frame = rate // 100
    n = len(audio) // frame
    if n == 0:
        return np.zeros(0)
    return np.sqrt((audio[: n * frame].astype(np.float64).reshape(n, frame) ** 2).mean(axis=1))


def near_duplicate(a: np.ndarray, b: np.ndarray, min_corr: float = 0.98, max_len_diff: float = 0.03) -> bool:
    """Two envelopes of (almost) the same length whose shapes match, at the best
    shift of up to 100 ms."""
    if len(a) == 0 or len(b) == 0 or abs(len(a) - len(b)) > max_len_diff * max(len(a), len(b)):
        return False
    best = -1.0
    for shift in range(-10, 11):
        x, y = (a[shift:], b) if shift >= 0 else (a, b[-shift:])
        m = min(len(x), len(y))
        if m < 10 or np.std(x[:m]) == 0 or np.std(y[:m]) == 0:
            continue
        best = max(best, float(np.corrcoef(x[:m], y[:m])[0, 1]))
    return best >= min_corr


def drop_near_duplicates(rows: list[dict], envelopes: dict[str, np.ndarray]) -> tuple[list[dict], list[dict]]:
    """Within each speaker and prompt, keep the higher-priority clip of any
    near-duplicate pair. Returns (kept, dropped with reason near_duplicate)."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["speaker"], " ".join(words_of(r["text"])))].append(r)
    kept, dropped = [], []
    for rs in groups.values():
        rs = sorted(rs, key=lambda r: (-r["priority"], r["created_at"]))
        mine: list[dict] = []
        for r in rs:
            env = envelopes.get(r["utt_id"])
            if env is not None and any(near_duplicate(env, envelopes[k["utt_id"]]) for k in mine if k["utt_id"] in envelopes):
                dropped.append({**r, "reason": "near_duplicate"})
            else:
                mine.append(r)
        kept += mine
    kept.sort(key=lambda r: r["created_at"])
    return kept, dropped


# ── which recordings to keep at all (backend donation-policy.ts; keep the two in step) ──
POLICY = {
    "max_per_prompt": 2,
    "max_per_day": 20,
    "sample_rate": 0.2,
    "prompt_region_quota": 30,
    "min_duration_ms": 500,
    "max_duration_ms": 20000,
    "min_voiced_ms": 500,
    "uncertain": (40, 85),
    "disagree_points": 20,
}
_IPA_VOWELS = set("aeiouyæɑɒɔəɚɛɜɝɪʊʌɐɘɵøœɤɯ")


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def policy_gate(kind: str, text: str, s: dict, p: dict = POLICY) -> str | None:
    s = s if isinstance(s, dict) else {}
    if kind == "word" and s.get("status") == "not_heard":
        return "not_heard"
    if kind == "word" and s.get("status") == "other_word":
        return "wrong_prompt"
    d = s.get("duration_ms")
    if _num(d) and d < p["min_duration_ms"]:
        return "too_short"
    if _num(d) and d > p["max_duration_ms"]:
        return "too_long"
    if kind == "sentence":
        v = s.get("voiced_ms")
        if (_num(v) and v < p["min_voiced_ms"]) or not (s.get("heard_text") or "").strip():
            return "too_quiet"
        if wer(text, s.get("heard_text") or "") > FILTERS["max_prompt_wer"]:
            return "wrong_prompt"
    return None


def has_hard_ipa(ipa: str | None) -> bool:
    if not ipa:
        return False
    x = re.sub(r"[/\[\]ˈˌ.ː\s]", "", ipa)
    if re.search("[θðʃʒ]", x):
        return True
    return len(x) >= 2 and x[-1] not in _IPA_VOWELS and x[-2] not in _IPA_VOWELS


def useful_reason(kind: str, target_ipa: str | None, s: dict, p: dict = POLICY) -> str | None:
    s = s if isinstance(s, dict) else {}
    if kind == "sentence" and any(isinstance(w, dict) and w.get("status") not in (None, "ok") for w in s.get("words") or []):
        return "flagged"
    if kind == "word" and any(isinstance(y, dict) and y.get("wobbly") for y in s.get("syllables") or []):
        return "flagged"
    total, g = s.get("total"), (s.get("gopt") or {}).get("total") if isinstance(s.get("gopt"), dict) else None
    if kind == "sentence" and _num(total) and _num(g) and abs(total - g) >= p["disagree_points"]:
        return "disagree"
    if _num(total) and p["uncertain"][0] <= total <= p["uncertain"][1]:
        return "uncertain"
    if kind == "word" and has_hard_ipa(target_ipa):
        return "hard_sound"
    return None


def vn_day(iso: str) -> str:
    """The calendar day in Vietnam (UTC+7, no daylight saving) of an ISO time."""
    from datetime import datetime, timedelta, timezone

    t = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.astimezone(timezone(timedelta(hours=7))).strftime("%Y-%m-%d")


def apply_policy(records: list[dict], p: dict = POLICY) -> dict[str, tuple[str, str]]:
    """The backend's capture rules, replayed over recordings already kept.
    records: {key, speaker, kind, text, target_ipa, scores, region, created_at,
    kept_reason (set when the backend already chose it)}. Oldest first, as the
    backend would have seen them. Returns key → ("keep" | "drop", reason). The
    random 1-in-5 is a hash of the key, so a dry run and --apply agree."""
    out: dict[str, tuple[str, str]] = {}
    per_prompt: dict[tuple, int] = defaultdict(int)
    per_day: dict[tuple, int] = defaultdict(int)
    per_region: dict[tuple, int] = defaultdict(int)
    for r in sorted(records, key=lambda r: r["created_at"]):
        kind, norm = r["kind"], " ".join(words_of(r["text"]))
        pk, dk, rk = (r["speaker"], kind, norm), (r["speaker"], vn_day(r["created_at"])), (kind, norm, r.get("region"))
        if r.get("kept_reason"):
            decision = ("keep", r["kept_reason"])
        elif (gate := policy_gate(kind, r["text"], r.get("scores"), p)):
            decision = ("drop", gate)
        elif per_prompt[pk] >= p["max_per_prompt"]:
            decision = ("drop", "repeat_attempt")
        elif per_day[dk] >= p["max_per_day"]:
            decision = ("drop", "daily_cap")
        else:
            reason = useful_reason(kind, r.get("target_ipa"), r.get("scores"), p)
            if not reason:
                reason = "sample" if _h("sample:" + r["key"]) < p["sample_rate"] else None
            if not reason:
                decision = ("drop", "not_sampled")
            elif reason not in ("flagged", "disagree") and per_region[rk] >= p["prompt_region_quota"]:
                decision = ("drop", "region_quota")
            else:
                decision = ("keep", reason)
        if decision[0] == "keep":
            per_prompt[pk] += 1
            per_day[dk] += 1
            per_region[rk] += 1
        out[r["key"]] = decision
    return out


# ── speaker splits ────────────────────────────────────────────────────────
SPLIT_SHARES = (("train", 0.70), ("val", 0.15), ("test", 0.15))


def _h(s: str) -> float:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) / float(16**12)


def assign_splits(speakers: dict[str, str | None], existing: dict[str, str]) -> dict[str, str]:
    """speaker → train / val / test. Speakers already assigned keep their split
    (so the test set stays frozen); new ones fill each region toward 70/15/15,
    in a stable hash order."""
    out = dict(existing)
    by_region: dict[str, list[str]] = defaultdict(list)
    for spk, region in speakers.items():
        by_region[region or "unknown"].append(spk)
    for region, spks in by_region.items():
        counts = {name: sum(1 for s in spks if out.get(s) == name) for name, _ in SPLIT_SHARES}
        for spk in sorted((s for s in spks if s not in out), key=_h):
            total = sum(counts.values()) + 1
            # the split furthest below its share takes the speaker
            name = max(SPLIT_SHARES, key=lambda x: x[1] * total - counts[x[0]])[0]
            out[spk] = name
            counts[name] += 1
    return out


# ── labels ────────────────────────────────────────────────────────────────
UTT_KEYS = ("accuracy", "completeness", "fluency", "prosodic", "total")


def merge_labels(item: dict, labels: list[dict]) -> dict | None:
    """Average the raters' labels of one clip into speechocean762's format
    (scores.json). None when every rater marked it unusable."""
    usable = [lb for lb in labels if not lb.get("unusable")]
    if not usable:
        return None
    mean = lambda xs: round(float(np.mean(xs)), 2)  # noqa: E731
    words = []
    for wi, w in enumerate(item["words"]):
        lw = [lb["words"][wi] for lb in usable]
        words.append(
            {
                "text": w["text"].upper(),
                "phones": w["phones"],
                "phones-accuracy": [mean([x["phones"][pi] for x in lw]) for pi in range(len(w["phones"]))],
                "accuracy": mean([x["accuracy"] for x in lw]),
                "stress": mean([x["stress"] for x in lw]),
                "total": mean([x["total"] for x in lw]),
                "mispronunciations": sorted(
                    {(pi, s) for x in lw for pi, s in enumerate(x.get("said") or []) if s},
                ),
            }
        )
        words[-1]["mispronunciations"] = [
            {"index": pi, "canonical-phone": w["phones"][pi], "pronounced-phone": s} for pi, s in words[-1]["mispronunciations"]
        ]
    out = {"text": item["text"].upper(), "words": words, "raters": len(usable)}
    for k in UTT_KEYS:
        out[k] = mean([lb["utterance"][k] for lb in usable])
    return out


def cohen_kappa(a: list[int], b: list[int]) -> float:
    if not a:
        return float("nan")
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def pcc(a: list[float], b: list[float]) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def agreement(items: dict[str, dict], by_utt: dict[str, list[dict]]) -> dict:
    """Between the first two raters of every double-labelled clip: phone kappa
    (0 / 1 / 2), word accuracy PCC, utterance total PCC."""
    pa, pb, wa, wb, ua, ub, n = [], [], [], [], [], [], 0
    for utt, labels in by_utt.items():
        usable = [lb for lb in labels if not lb.get("unusable")]
        if len(usable) < 2 or utt not in items:
            continue
        n += 1
        x, y = usable[0], usable[1]
        for wx, wy in zip(x["words"], y["words"]):
            pa += [int(round(v)) for v in wx["phones"]]
            pb += [int(round(v)) for v in wy["phones"]]
            wa.append(wx["accuracy"])
            wb.append(wy["accuracy"])
        ua.append(x["utterance"]["total"])
        ub.append(y["utterance"]["total"])
    return {"clips": n, "phone_kappa": cohen_kappa(pa, pb), "word_accuracy_pcc": pcc(wa, wb), "utterance_total_pcc": pcc(ua, ub)}


def to_gopt_labels(score: dict, phone_index: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """One clip's merged labels → GOPT's arrays: phone (50, 2) [phone id, 0–2],
    word (50, 4) [accuracy, stress, total, word index] per phone, utterance (5,);
    padding is −1, as in GOPT's gen_seq_data_*.py. Also returns the phone list."""
    phn = np.full((MAX_PHONES, 2), -1.0)
    word = np.full((MAX_PHONES, 4), -1.0)
    phones: list[str] = []
    k = 0
    for wi, w in enumerate(score["words"]):
        for p, acc in zip(w["phones"], w["phones-accuracy"]):
            if k >= MAX_PHONES:
                raise ValueError("more than 50 phones")
            phn[k] = [phone_index[p.rstrip("012")], acc]
            word[k] = [w["accuracy"], w["stress"], w["total"], wi]
            phones.append(p)
            k += 1
    utt = np.array([score[key] for key in UTT_KEYS], dtype=float)
    return phn, word, utt, phones


def read_jsonl(path: str) -> list[dict]:
    try:
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    except FileNotFoundError:
        return []


def write_jsonl(path: str, rows: list[dict]) -> None:
    import os

    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
