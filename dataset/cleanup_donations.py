"""Deletes donated recordings we will never use, from the bucket and the database.

  python cleanup_donations.py --work /work            dry run: prints what it would delete, changes nothing
  python cleanup_donations.py --work /work --apply    deletes, after you type the number shown

Run `export_donations.py` first: this reads the decrypted metadata, the
export's rejections, the triage decisions and the labels in the work folder.

A recording is deleted when:
  - the backend's capture rules (common.apply_policy, the same as
    donation-policy.ts) would not have kept it: can't be labelled, a third
    attempt at a prompt, past 20 that day, a clear pass or fail not picked
    as the 1-in-5 sample, or past 30 per prompt per region;
  - the export left it out (silent, noisy, clipped, wrong prompt, unknown
    word, near duplicate, repeat attempt…), except `unreadable` (perhaps the
    wrong key) and `speaker_cap` (still good, just not labelled yet);
  - every part of it was dropped in triage.
A recording with any label is never deleted. Donors queued for deletion are
left to the backend's own cleanup job.

--apply deletes both encrypted objects and the voice_donations row of each,
removes the local copies, writes one line per recording (key and reason, no
audio, no text) to work/cleanup-log.jsonl, and fills text_norm, region and
kept_reason on the recordings it keeps, so the backend's caps count them.
Deletion can't be undone.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from export_donations import DirSource, S3Source, recording_of, utt_id  # noqa: E402

KEEP_REJECTED = {"unreadable", "speaker_cap"}
SUFFIXES = (".audio.enc", ".json.enc")


def load_db(db_url: str) -> tuple[list[dict], set[str]]:
    import psycopg

    with psycopg.connect(db_url) as conn:
        cur = conn.execute(
            "select object_key, donor_code::text, kind, created_at, text_norm, region, kept_reason from public.voice_donations"
        )
        cols = [c.name for c in cur.description]
        rows = [dict(zip(cols, r)) for r in cur]
        gone = {str(r[0]) for r in conn.execute("select donor_code from public.voice_donation_deletions where done_at is null")}
    for r in rows:
        if hasattr(r["created_at"], "isoformat"):
            r["created_at"] = r["created_at"].isoformat()
    return rows, gone


def plan(work: str, db_rows: list[dict], gone: set[str]) -> dict:
    """Decides, for every listed recording, keep or delete and why. Pure apart from reading the work folder."""
    labelled: set[str] = set()
    labels_dir = os.path.join(work, "labels")
    for rater in os.listdir(labels_dir) if os.path.isdir(labels_dir) else []:
        for f in os.listdir(os.path.join(labels_dir, rater)):
            if f.endswith(".json"):
                labelled.add(recording_of(f[:-5]))
    triage_path = os.path.join(work, "triage.json")
    triage = json.load(open(triage_path)) if os.path.exists(triage_path) else {}
    live_parts: dict[str, int] = defaultdict(int)
    dropped_parts: dict[str, str] = {}
    for r in common.read_jsonl(os.path.join(work, "manifest.jsonl")):
        t = triage.get(r["utt_id"], {})
        if t.get("decision") == "drop":
            dropped_parts.setdefault(recording_of(r["utt_id"]), "triage_" + (t.get("reason") or "drop"))
        else:
            live_parts[recording_of(r["utt_id"])] += 1
    rejected = {recording_of(r["utt_id"]): r["reason"] for r in common.read_jsonl(os.path.join(work, "rejected.jsonl"))}

    records, not_exported, skipped_gone = [], 0, 0
    by_key = {}
    for row in db_rows:
        if row["donor_code"] in gone:
            skipped_gone += 1
            continue
        meta_path = os.path.join(work, "meta", utt_id(row["object_key"]) + ".json")
        if not os.path.exists(meta_path):
            not_exported += 1
            continue
        meta = json.load(open(meta_path, encoding="utf-8"))
        rec = {
            "key": row["object_key"],
            "speaker": row["donor_code"],
            "kind": row["kind"],
            "text": meta.get("text", ""),
            "target_ipa": meta.get("target_ipa"),
            "scores": meta.get("scores"),
            "region": meta.get("region"),
            "created_at": row["created_at"],
            "kept_reason": row.get("kept_reason") or meta.get("kept_reason"),
        }
        records.append(rec)
        by_key[rec["key"]] = rec

    policy = common.apply_policy(records)
    delete, keep = {}, {}
    for key, (decision, why) in policy.items():
        uid = utt_id(key)
        if uid in labelled:
            keep[key] = why if decision == "keep" else None
        elif decision == "drop":
            delete[key] = why
        elif live_parts.get(uid):
            keep[key] = why
        elif uid in dropped_parts:
            delete[key] = dropped_parts[uid]
        elif uid in rejected and rejected[uid] not in KEEP_REJECTED:
            delete[key] = rejected[uid]
        else:
            keep[key] = why
    return {"delete": delete, "keep": keep, "records": by_key, "not_exported": not_exported, "skipped_gone": skipped_gone, "labelled": len(labelled)}


def report(p: dict, work: str) -> str:
    recs = p["records"]
    size = 0
    for key in p["delete"]:
        f = os.path.join(work, "audio", utt_id(key) + ".wav")
        size += os.path.getsize(f) if os.path.exists(f) else 0
    lines = [
        f"recordings checked: {len(recs)}  (not exported yet: {p['not_exported']}; donors queued for deletion, left to the backend: {p['skipped_gone']})",
        f"would delete: {len(p['delete'])} from {len({recs[k]['speaker'] for k in p['delete']})} donor(s), about {size / 1e6:.1f} MB of audio",
        *[f"  {k}: {v}" for k, v in Counter(p["delete"].values()).most_common()],
        f"would keep: {len(p['keep'])} (labelled: {p['labelled']})",
        *[f"  {k or 'labelled'}: {v}" for k, v in Counter(p["keep"].values()).most_common()],
    ]
    return "\n".join(lines)


def apply(p: dict, work: str, db_url: str, src) -> None:
    import psycopg

    keys = sorted(p["delete"])
    src.delete([k + s for k in keys for s in SUFFIXES])
    recs = p["records"]
    with psycopg.connect(db_url) as conn:
        conn.execute("delete from public.voice_donations where object_key = any(%s)", (keys,))
        for key, why in p["keep"].items():
            r = recs[key]
            conn.execute(
                "update public.voice_donations set text_norm = %s, region = coalesce(region, %s), kept_reason = coalesce(kept_reason, %s)"
                " where object_key = %s",
                (" ".join(common.words_of(r["text"])), r["region"], why, key),
            )
    at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(os.path.join(work, "cleanup-log.jsonl"), "a", encoding="utf-8") as fh:
        for k in keys:
            fh.write(json.dumps({"at": at, "key": k, "reason": p["delete"][k]}) + "\n")
    gone = {utt_id(k) for k in keys}
    for d, ext in (("audio", ".wav"), ("meta", ".json")):
        folder = os.path.join(work, d)
        for f in os.listdir(folder) if os.path.isdir(folder) else []:
            if f.endswith(ext) and recording_of(f[: -len(ext)]) in gone:
                os.remove(os.path.join(folder, f))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--source", default="s3", help="s3 (default) or dir:<folder laid out like the bucket>")
    ap.add_argument("--db-url", default=os.environ.get("DATABASE_ADMIN_URL"))
    ap.add_argument("--apply", action="store_true", help="really delete (asks you to type the number first)")
    ap.add_argument("--yes", action="store_true", help="with --apply: don't ask (tests only)")
    args = ap.parse_args()
    if not args.db_url:
        sys.exit("set DATABASE_ADMIN_URL (or --db-url)")
    if not os.path.exists(os.path.join(args.work, "manifest.jsonl")):
        sys.exit("run export first: no manifest.jsonl in the dataset folder")

    db_rows, gone = load_db(args.db_url)
    p = plan(args.work, db_rows, gone)
    print(report(p, args.work))
    if not args.apply:
        print("\nDry run: nothing was changed. To delete, run again with --apply.")
        return
    n = len(p["delete"])
    if n == 0:
        print("Nothing to delete.")
    elif not args.yes:
        answer = input(f"\nThis permanently deletes {n} recording(s) from the bucket and the database. Type {n} to go ahead: ")
        if answer.strip() != str(n):
            sys.exit("Not deleted.")
    src = S3Source() if args.source == "s3" else DirSource(args.source.split(":", 1)[1])
    apply(p, args.work, args.db_url, src)
    print(f"Deleted {n} recording(s); kept recordings updated. Log: {os.path.join(args.work, 'cleanup-log.jsonl')}")
    print("Run export again before labelling.")


if __name__ == "__main__":
    main()
