"""Step 1: donated recordings → a clean, label-ready dataset on this Mac.

  python export_donations.py --work /work [--source s3 | --source dir:<mirror>] [--no-db]

For every donated recording (voice-donations bucket, `donations/<donor>/<yyyy-mm>/<id>`):
  1. checks it may still be used: listed in public.voice_donations and its donor
     code not queued in public.voice_donation_deletions (needs the database);
  2. decrypts audio + metadata with VOICE_DONATION_KEY and converts the audio to
     16 kHz mono wav (work/audio/<id>.wav, metadata in work/meta/<id>.json);
  3. measures quality, looks up each word's phones (CMUdict, as the scorer's
     GOPT), splits sentences over GOPT's 50 phones into runs of whole words
     (work/audio/<id>-p<n>.wav), applies the filters in common.FILTERS, drops
     near duplicates and applies the per-speaker caps;
  4. writes work/manifest.jsonl (clips to label), work/rejected.jsonl (why the
     others were left out) and work/summary.txt.

Re-running only fetches new recordings, and deletes the local copies of any
recording that was withdrawn or expired, so the work folder never keeps
audio a learner asked to delete. Nothing is uploaded anywhere.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

PREFIX = "donations/"


# ── sources ───────────────────────────────────────────────────────────────
class S3Source:
    def __init__(self) -> None:
        import boto3

        self.bucket = os.environ.get("VOICE_DONATION_BUCKET", "voice-donations")
        self.s3 = boto3.client(
            "s3",
            endpoint_url=os.environ.get("STORAGE_ENDPOINT", "http://rustfs:9000"),
            aws_access_key_id=os.environ.get("STORAGE_ACCESS_KEY", "rustfsadmin"),
            aws_secret_access_key=os.environ.get("STORAGE_SECRET_KEY", "rustfsadmin"),
            region_name=os.environ.get("STORAGE_REGION", "us-east-1"),
            config=__import__("botocore.config", fromlist=["Config"]).Config(s3={"addressing_style": "path"}),
        )

    def prefixes(self) -> set[str]:
        out: set[str] = set()
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=PREFIX):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".json.enc"):
                    out.add(obj["Key"][: -len(".json.enc")])
        return out

    def read(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def delete(self, keys: list[str]) -> None:
        for i in range(0, len(keys), 1000):
            res = self.s3.delete_objects(Bucket=self.bucket, Delete={"Objects": [{"Key": k} for k in keys[i : i + 1000]], "Quiet": True})
            if res.get("Errors"):
                raise RuntimeError(f"{len(res['Errors'])} object(s) not deleted, e.g. {res['Errors'][0].get('Code')}")


class DirSource:
    """A local folder laid out like the bucket (tests, or a copy made with `aws s3 sync`)."""

    def __init__(self, root: str) -> None:
        self.root = root

    def prefixes(self) -> set[str]:
        out: set[str] = set()
        for dirpath, _, files in os.walk(os.path.join(self.root, PREFIX)):
            for f in files:
                if f.endswith(".json.enc"):
                    out.add(os.path.relpath(os.path.join(dirpath, f), self.root)[: -len(".json.enc")])
        return out

    def read(self, key: str) -> bytes:
        with open(os.path.join(self.root, key), "rb") as fh:
            return fh.read()

    def delete(self, keys: list[str]) -> None:
        for k in keys:
            try:
                os.remove(os.path.join(self.root, k))
            except FileNotFoundError:
                pass


def allowed_prefixes(db_url: str) -> tuple[set[str], set[str]]:
    """(object keys still listed in voice_donations, donor codes queued for deletion)."""
    import psycopg

    with psycopg.connect(db_url) as conn:
        keys = {r[0] for r in conn.execute("select object_key from public.voice_donations")}
        gone = {str(r[0]) for r in conn.execute("select donor_code from public.voice_donation_deletions where done_at is null")}
    return keys, gone


# ── per clip ──────────────────────────────────────────────────────────────
def to_wav(data: bytes, path: str) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(common.RATE), "-f", "f32le", "pipe:1"],
        input=data,
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise ValueError("not decodable audio")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    write_wav(audio, path)
    return audio


def write_wav(audio: np.ndarray, path: str) -> None:
    import wave

    with wave.open(path + ".tmp", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(common.RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    os.replace(path + ".tmp", path)


def read_wav(path: str) -> np.ndarray:
    import wave

    with wave.open(path, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def utt_id(prefix: str) -> str:
    return prefix.rsplit("/", 1)[-1]


CHUNK_RE = re.compile(r"-p\d+$")


def recording_of(utt: str) -> str:
    """The recording a clip comes from: a long sentence's parts are <id>-p1, <id>-p2…"""
    return CHUNK_RE.sub("", utt)


def word_list(meta: dict, phones_mod) -> tuple[list[dict], list[str]]:
    """[{text, phones}] for the clip and the words CMUdict doesn't know."""
    if meta.get("kind") == "word":
        pairs = [(meta["text"].strip(), phones_mod.word_phones(meta["text"].strip()))]
    else:
        pairs = phones_mod.sentence_phones(meta.get("text", ""))
    words = [{"text": w, "phones": p} for w, p in pairs]
    return words, [w["text"] for w in words if not w["phones"]]


def compact_scores(s: dict | None) -> dict:
    """The scorer's reply, trimmed to what helps choose clips (never used as a label)."""
    s = s or {}
    out = {k: s[k] for k in ("total", "status", "heard_text") if k in s}
    if isinstance(s.get("gopt"), dict):
        out["gopt_total"] = s["gopt"].get("total")
    return out


def split_sentence(row: dict, meta: dict, audio: np.ndarray, work: str) -> list[dict] | None:
    """A sentence over 50 phones → one row per run of whole words (each with its
    own wav), or None when the scorer's word times can't place the cuts."""
    chunks = common.chunk_words(row["words"], (meta.get("scores") or {}).get("words"))
    if not chunks:
        return None
    out = []
    for n, c in enumerate(chunks, 1):
        uid = f"{row['utt_id']}-p{n}"
        path = os.path.join(work, "audio", uid + ".wav")
        part = audio[int(c["start"] * common.RATE) : int(c["end"] * common.RATE)]
        if not os.path.exists(path):
            write_wav(part, path)
        words = row["words"][c["first"] : c["last"] + 1]
        tags = common.hard_sounds(words)
        out.append({
            **row,
            "utt_id": uid,
            "parent": row["utt_id"],
            "text": " ".join(w["text"] for w in words),
            "words": words,
            "audio": f"audio/{uid}.wav",
            "quality": common.quality(part),
            "tags": tags,
            "priority": common.priority(meta, tags),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="dataset folder on this Mac (outside git)")
    ap.add_argument("--source", default="s3", help="s3 (default) or dir:<folder laid out like the bucket>")
    ap.add_argument("--db-url", default=os.environ.get("DATABASE_ADMIN_URL"), help="Postgres URL (default $DATABASE_ADMIN_URL)")
    ap.add_argument("--no-db", action="store_true", help="skip the consent/deletion check (tests only)")
    ap.add_argument("--speech-app", default=os.environ.get("SPEECH_APP", "/srv"), help="folder holding the scorer's app/ package")
    args = ap.parse_args()

    sys.path.insert(0, args.speech_app)
    from app import phones as phones_mod  # CMUdict lookup, same as the scorer's GOPT

    key = common.parse_key(os.environ.get("VOICE_DONATION_KEY"))
    src = S3Source() if args.source == "s3" else DirSource(args.source.split(":", 1)[1])
    for d in ("audio", "meta"):
        os.makedirs(os.path.join(args.work, d), exist_ok=True)

    prefixes = src.prefixes()
    if args.no_db:
        print("! --no-db: not checking consent withdrawals and deletions. Don't use this output for training.")
    else:
        if not args.db_url:
            sys.exit("set DATABASE_ADMIN_URL (or --db-url), or pass --no-db for a test run")
        listed, gone = allowed_prefixes(args.db_url)
        prefixes = {p for p in prefixes if p in listed and p.split("/")[1] not in gone}
    wanted = {utt_id(p): p for p in prefixes}

    # Privacy first: local copies of recordings that may no longer be used go.
    purged = 0
    for d, ext in (("audio", ".wav"), ("meta", ".json")):
        for f in os.listdir(os.path.join(args.work, d)):
            if f.endswith(ext) and recording_of(f[: -len(ext)]) not in wanted:
                os.remove(os.path.join(args.work, d, f))
                purged += d == "audio"

    rows, rejected, fetched = [], [], 0
    for uid, prefix in sorted(wanted.items()):
        wav_path = os.path.join(args.work, "audio", uid + ".wav")
        meta_path = os.path.join(args.work, "meta", uid + ".json")
        try:
            if os.path.exists(meta_path) and os.path.exists(wav_path):
                meta = json.load(open(meta_path, encoding="utf-8"))
                audio = read_wav(wav_path)
            else:
                meta = json.loads(common.decrypt(src.read(prefix + ".json.enc"), key))
                audio = to_wav(common.decrypt(src.read(prefix + ".audio.enc"), key), wav_path)
                with open(meta_path, "w", encoding="utf-8") as fh:
                    json.dump(meta, fh, ensure_ascii=False)
                fetched += 1
        except Exception as err:  # noqa: BLE001 - reported per clip
            rejected.append({"utt_id": uid, "reason": "unreadable", "detail": str(err)[:200]})
            continue

        q = common.quality(audio)
        words, unknown = word_list(meta, phones_mod)
        n_phones = sum(len(w["phones"]) for w in words)
        tags = common.hard_sounds(words)
        row = {
            "utt_id": uid,
            "speaker": meta.get("donor_code") or prefix.split("/")[1],
            "region": meta.get("region"),
            "device": meta.get("device"),
            "kind": meta.get("kind"),
            "accent": meta.get("accent"),
            "app_locale": meta.get("app_locale"),
            "text": meta.get("text", ""),
            "target_ipa": meta.get("target_ipa"),
            "words": words,
            "audio": f"audio/{uid}.wav",
            "created_at": meta.get("created_at", ""),
            "consent_version": meta.get("text_version"),
            "quality": q,
            "scorer": compact_scores(meta.get("scores")),
            "tags": tags,
            "priority": common.priority(meta, tags),
            "kept_reason": meta.get("kept_reason"),
        }
        reason = common.reject_reason(meta, q, n_phones, unknown)
        if reason == "too_many_phones" and row["kind"] == "sentence":
            parts = split_sentence(row, meta, audio, args.work)
            if parts:
                for part in parts:
                    r = common.reject_reason(meta, part["quality"], sum(len(w["phones"]) for w in part["words"]), [])
                    (rejected if r else rows).append({**part, "reason": r} if r else part)
                continue
        if reason:
            rejected.append({**row, "reason": reason, **({"unknown": unknown} if unknown else {})})
        else:
            rows.append(row)

    # near duplicates: same speaker and prompt, (almost) the same sound
    envelopes = {}
    texts = Counter((r["speaker"], " ".join(common.words_of(r["text"]))) for r in rows)
    for r in rows:
        if texts[(r["speaker"], " ".join(common.words_of(r["text"])))] > 1:
            envelopes[r["utt_id"]] = common.envelope(read_wav(os.path.join(args.work, r["audio"])))
    rows, dups = common.drop_near_duplicates(rows, envelopes)
    rejected += dups

    kept, capped = common.cap_clips(rows)
    rejected += capped
    common.write_jsonl(os.path.join(args.work, "manifest.jsonl"), kept)
    common.write_jsonl(os.path.join(args.work, "rejected.jsonl"), rejected)

    by_reason = Counter(r["reason"] for r in rejected)
    lines = [
        f"recordings allowed: {len(wanted)} (new this run: {fetched}, local copies deleted: {purged})",
        f"kept for labelling: {len(kept)} from {len({r['speaker'] for r in kept})} speakers",
        "  kind:   " + ", ".join(f"{k} {v}" for k, v in Counter(r["kind"] for r in kept).most_common()),
        "  region: " + ", ".join(f"{k or 'not said'} {v}" for k, v in Counter(r["region"] for r in kept).most_common()),
        "  device: " + ", ".join(f"{k or '?'} {v}" for k, v in Counter(r["device"] for r in kept).most_common()),
        "  kept because: " + ", ".join(f"{k or 'before the rules'} {v}" for k, v in Counter(r.get("kept_reason") for r in kept).most_common()),
        "  hard sounds: " + ", ".join(f"{k} {v}" for k, v in Counter(t for r in kept for t in r["tags"]).most_common(12)),
        f"left out: {len(rejected)}",
        *[f"  {k}: {v}" for k, v in by_reason.most_common()],
        "filters: " + json.dumps(common.FILTERS),
    ]
    summary = "\n".join(lines)
    open(os.path.join(args.work, "summary.txt"), "w").write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
