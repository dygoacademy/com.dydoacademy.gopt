"""Step 2: the labelling page. A teacher listens to each clip and marks every
sound, word and the whole clip on speechocean762's scales.

  python label_server.py --work /work [--port 8770] [--host 127.0.0.1] [--double 0.2] [--triage]

Open http://localhost:8770, type your name, and label. Each label is saved at
once to work/labels/<rater>/<utt_id>.json, so closing the page loses nothing.

Who sees what: every clip is labelled once; a fixed `--double` share of clips
(chosen by id, the same every run) is shown to a second rater too, so
build_gopt_data.py can measure how much two teachers agree. Clips come in
priority order (export_donations.py), alternating regions.

With --triage it serves the quick sort instead: one clip at a time, Keep (K)
or Drop (D), saved to work/triage.json. Dropped clips never reach labelling,
and `cleanup_donations.py` deletes them from the bucket.

Standard library only. It serves recordings of real learners: keep the
default 127.0.0.1 unless you trust everyone on the network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

RATER_RE = re.compile(r"^[a-z0-9_-]{2,32}$")
UTT_RE = re.compile(r"^[0-9a-f-]{8,64}(-p\d{1,2})?$")  # a long sentence's parts end in -p1, -p2…
TRIAGE_REASONS = {"noise", "wrong_text", "no_speech", "not_learner"}


def is_double(utt: str, share: float) -> bool:
    return int(hashlib.sha256(utt.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < share


def validate(label: dict, item: dict) -> str | None:
    """Why a submitted label is malformed (None = fine)."""
    if label.get("unusable"):
        return None
    words = label.get("words")
    if not isinstance(words, list) or len(words) != len(item["words"]):
        return "words don't match the clip"
    for w, iw in zip(words, item["words"]):
        ph = w.get("phones")
        if not isinstance(ph, list) or len(ph) != len(iw["phones"]) or any(p not in (0, 1, 2) for p in ph):
            return f"phone marks for '{iw['text']}' must be 0, 1 or 2"
        for k, lo, hi in (("accuracy", 0, 10), ("stress", 5, 10), ("total", 0, 10)):
            if not isinstance(w.get(k), (int, float)) or not lo <= w[k] <= hi:
                return f"{k} for '{iw['text']}' must be {lo}–{hi}"
    u = label.get("utterance") or {}
    for k in common.UTT_KEYS:
        if not isinstance(u.get(k), (int, float)) or not 0 <= u[k] <= 10:
            return f"clip {k} must be 0–10"
    return None


class Store:
    def __init__(self, work: str, double: float) -> None:
        self.work, self.double = work, double
        self.lock = threading.Lock()
        self.all_items = {r["utt_id"]: r for r in common.read_jsonl(os.path.join(work, "manifest.jsonl"))}
        if not self.all_items:
            sys.exit(f"no clips: run export_donations.py first ({work}/manifest.jsonl is empty or missing)")
        self.triage_path = os.path.join(work, "triage.json")
        self.triage: dict[str, dict] = json.load(open(self.triage_path)) if os.path.exists(self.triage_path) else {}
        # clips dropped in triage are never labelled
        self.items = {u: r for u, r in self.all_items.items() if self.triage.get(u, {}).get("decision") != "drop"}
        self.labels: dict[str, dict[str, dict]] = defaultdict(dict)  # utt → rater → label
        root = os.path.join(work, "labels")
        os.makedirs(root, exist_ok=True)
        for rater in os.listdir(root):
            for f in os.listdir(os.path.join(root, rater)):
                if f.endswith(".json") and f[:-5] in self.all_items:
                    self.labels[f[:-5]][rater] = json.load(open(os.path.join(root, rater, f), encoding="utf-8"))
        # priority order, alternating regions so no region waits for another
        by_region: dict[str, list[dict]] = defaultdict(list)
        for r in sorted(self.all_items.values(), key=lambda r: (-r["priority"], r["created_at"])):
            by_region[r["region"] or "unknown"].append(r)
        self.triage_order: list[str] = []
        while any(by_region.values()):
            for q in by_region.values():
                if q:
                    self.triage_order.append(q.pop(0)["utt_id"])
        self.order = [u for u in self.triage_order if u in self.items]

    def triage_queue(self) -> list[str]:
        """Clips nobody has sorted or labelled yet, in labelling order."""
        return [u for u in self.triage_order if u not in self.triage and u not in self.labels]

    def save_triage(self, rater: str, utt: str, decision: str, reason: str | None) -> None:
        with self.lock:
            self.triage[utt] = {"decision": decision, "reason": reason, "rater": rater,
                                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            tmp = self.triage_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.triage, fh, indent=1, sort_keys=True)
            os.replace(tmp, self.triage_path)
            if decision == "drop":
                self.items.pop(utt, None)
                self.order = [u for u in self.order if u != utt]
            elif utt not in self.items:
                self.items[utt] = self.all_items[utt]
                self.order = [u for u in self.triage_order if u in self.items]

    def wanted_by(self, utt: str) -> int:
        return 2 if is_double(utt, self.double) else 1

    def queue(self, rater: str) -> list[str]:
        """Clips this rater should label next: second opinions first (they're
        what agreement needs), then unlabelled clips."""
        second, first = [], []
        for utt in self.order:
            done = self.labels.get(utt, {})
            if rater in done or len(done) >= self.wanted_by(utt):
                continue
            (second if done else first).append(utt)
        return second + first

    def stats(self, rater: str | None = None) -> dict:
        per_rater: dict[str, int] = defaultdict(int)
        for d in self.labels.values():
            for r in d:
                per_rater[r] += 1
        complete = sum(1 for u in self.items if len(self.labels.get(u, {})) >= self.wanted_by(u))
        out = {"clips": len(self.items), "complete": complete, "by_rater": dict(per_rater),
               "double_done": sum(1 for d in self.labels.values() if len(d) >= 2)}
        if rater:
            out["left_for_you"] = len(self.queue(rater))
        return out

    def save(self, rater: str, utt: str, label: dict) -> None:
        d = os.path.join(self.work, "labels", rater)
        os.makedirs(d, exist_ok=True)
        label = {**label, "utt_id": utt, "rater": rater, "labelled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        tmp = os.path.join(d, utt + ".json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(label, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, os.path.join(d, utt + ".json"))
        self.labels[utt][rater] = label


def public_item(r: dict) -> dict:
    """What the page shows. The scorer's own scores are left out on purpose:
    seeing them would nudge the teacher toward the machine's answer."""
    keys = ("utt_id", "kind", "text", "target_ipa", "words", "accent", "tags")
    return {k: r.get(k) for k in keys}


def make_handler(store: Store, triage: bool = False):
    page = open(os.path.join(HERE, "triage.html" if triage else "label.html"), "rb").read()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:  # no clip ids or names in the terminal
            pass

        def send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj, code: int = 200) -> None:
            self.send(code, json.dumps(obj, ensure_ascii=False).encode())

        def rater(self, q: dict) -> str | None:
            r = (q.get("rater") or [""])[0].strip().lower()
            return r if RATER_RE.match(r) else None

        def do_GET(self) -> None:
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                return self.send(200, page, "text/html; charset=utf-8")
            if u.path.startswith("/audio/") and u.path.endswith(".wav"):
                utt = u.path[len("/audio/") : -4]
                if not UTT_RE.match(utt) or utt not in store.all_items:
                    return self.json({"error": "no such clip"}, 404)
                return self.send(200, open(os.path.join(store.work, store.all_items[utt]["audio"]), "rb").read(), "audio/wav")
            rater = self.rater(q)
            if not rater:
                return self.json({"error": "name must be 2–32 letters, digits, - or _"}, 400)
            if u.path == "/api/triage/next":
                q = store.triage_queue()
                return self.json({"item": public_item(store.all_items[q[0]]) if q else None, "left": len(q)})
            if u.path == "/api/next":
                skip = set(q.get("skip", [""])[0].split(","))
                nxt = next((x for x in store.queue(rater) if x not in skip), None)
                return self.json({"item": public_item(store.items[nxt]) if nxt else None, "stats": store.stats(rater)})
            if u.path == "/api/item":
                utt = (q.get("utt") or [""])[0]
                if utt not in store.items:
                    return self.json({"error": "no such clip"}, 404)
                return self.json({"item": public_item(store.items[utt]), "label": store.labels.get(utt, {}).get(rater)})
            if u.path == "/api/mine":
                mine = [(lb["labelled_at"], utt) for utt, d in store.labels.items() for r, lb in d.items() if r == rater]
                return self.json({"utts": [utt for _, utt in sorted(mine)]})
            return self.json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            u = urlparse(self.path)
            rater = self.rater(parse_qs(u.query))
            if u.path not in ("/api/label", "/api/triage") or not rater:
                return self.json({"error": "bad request"}, 400)
            try:
                body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 200_000)))
            except (ValueError, json.JSONDecodeError):
                return self.json({"error": "not JSON"}, 400)
            if u.path == "/api/triage":
                utt, decision, reason = body.get("utt_id", ""), body.get("decision"), body.get("reason")
                if utt not in store.all_items or decision not in ("keep", "drop"):
                    return self.json({"error": "bad request"}, 400)
                if decision == "drop" and reason not in TRIAGE_REASONS:
                    return self.json({"error": "say why it's dropped"}, 422)
                store.save_triage(rater, utt, decision, reason if decision == "drop" else None)
                return self.json({"ok": True, "left": len(store.triage_queue())})
            utt = body.get("utt_id", "")
            if utt not in store.items:
                return self.json({"error": "no such clip"}, 404)
            label = body.get("label") or {}
            err = validate(label, store.items[utt])
            if err:
                return self.json({"error": err}, 422)
            store.save(rater, utt, label)
            return self.json({"ok": True, "stats": store.stats(rater)})

    return H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--double", type=float, default=0.2, help="share of clips labelled by two raters (default 0.2)")
    ap.add_argument("--triage", action="store_true", help="quick keep / drop sort instead of labelling")
    args = ap.parse_args()
    store = Store(args.work, args.double)
    if args.triage:
        print(f"{len(store.triage_queue())} clips to sort. Open http://localhost:{args.port}  (Ctrl+C to stop)")
    else:
        print(f"{len(store.items)} clips, {store.stats()['complete']} done. Open http://localhost:{args.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer((args.host, args.port), make_handler(store, args.triage)).serve_forever()


if __name__ == "__main__":
    main()
