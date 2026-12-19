"""Tests for the dataset tools: no models, no network, no real recordings.

  dataset/run.sh test          (or: SPEECH_APP=<docker/speech> python -m pytest -q test_common.py)
"""

import io
import json
import os
import sys
import types
import wave

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

SPEECH_APP = os.environ.get("SPEECH_APP", "/srv")
KEY = bytes(range(32))


def wav_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def speechlike(seconds=2.0, seed=0, noise=0.0005):
    """Voiced bursts with short pauses: passes the quality filters."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(16000 * seconds)) / 16000
    env = (np.sin(2 * np.pi * 2.5 * t) > -0.6).astype(float)
    return (0.3 * np.sin(2 * np.pi * 180 * t) * env + noise * rng.standard_normal(len(t))).astype(np.float32)


# ── crypto ────────────────────────────────────────────────────────────────
def test_decrypt_round_trip_and_tamper():
    sealed = common.encrypt(b"hello", KEY)
    assert sealed[:4] == b"DYV1"
    assert common.decrypt(sealed, KEY) == b"hello"
    with pytest.raises(Exception):
        common.decrypt(sealed[:-1] + bytes([sealed[-1] ^ 1]), KEY)
    with pytest.raises(ValueError):
        common.decrypt(b"nope" + sealed[4:], KEY)


def test_matches_backend_layout():
    """Same layout as voice-donation.crypto.ts: magic | iv | tag | ciphertext."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    iv = b"\x01" * 12
    out = AESGCM(KEY).encrypt(iv, b"abc", None)  # ciphertext + tag
    node_style = b"DYV1" + iv + out[-16:] + out[:-16]
    assert common.decrypt(node_style, KEY) == b"abc"


def test_parse_key():
    import base64

    assert common.parse_key(base64.b64encode(KEY).decode()) == KEY
    with pytest.raises(ValueError):
        common.parse_key("c2hvcnQ=")


# ── quality and filters ───────────────────────────────────────────────────
def test_quality_and_filters():
    good = common.quality(speechlike())
    assert good["voiced_ratio"] > 0.5 and good["snr_db"] > 20 and good["clipped"] == 0
    meta = {"kind": "sentence", "text": "We call it bear", "scores": {"heard_text": "we call it bear"}}
    assert common.reject_reason(meta, good, 10, []) is None
    assert common.reject_reason(meta, common.quality(np.zeros(16000, np.float32)), 10, []) == "silent"
    assert common.reject_reason(meta, common.quality(speechlike(0.3)), 10, []) == "too_short"
    noisy = speechlike(noise=0.2)
    assert common.reject_reason(meta, common.quality(noisy), 10, []) == "noisy"
    loud = np.clip(speechlike() * 10, -1, 1)
    assert common.reject_reason(meta, common.quality(loud), 10, []) == "clipped"
    wrong = {**meta, "scores": {"heard_text": "the weather is nice today"}}
    assert common.reject_reason(wrong, good, 10, []) == "wrong_prompt"
    # a mispronounced word is NOT a wrong prompt: those are the clips we want
    close = {**meta, "scores": {"heard_text": "we call it beer"}}
    assert common.reject_reason(close, good, 10, []) is None
    assert common.reject_reason(meta, good, 51, []) == "too_many_phones"
    assert common.reject_reason(meta, good, 9, ["xyzzy"]) == "unknown_word"
    word = {"kind": "word", "text": "think", "scores": {"status": "not_heard"}}
    assert common.reject_reason(word, good, 4, []) == "not_heard"


def test_wer():
    assert common.wer("a b c d", "a b c d") == 0
    assert common.wer("a b c d", "a x c") == 0.5
    assert common.wer("", "") == 0


def test_hard_sounds_and_priority():
    words = [{"text": "think", "phones": ["TH", "IH1", "NG", "K"]}, {"text": "walked", "phones": ["W", "AO1", "K", "T"]}]
    tags = common.hard_sounds(words)
    assert "TH" in tags and "final_K" in tags and "final_T" in tags and "cluster_end" in tags
    unsure = common.priority({"kind": "word", "scores": {"total": 60, "status": "other_word"}}, tags)
    sure = common.priority({"kind": "word", "scores": {"total": 98, "status": "ok"}}, [])
    assert unsure > sure > 0


def test_caps():
    rows = [
        {"speaker": "a", "text": "Hi there", "created_at": f"2026-10-0{i}", "priority": i} for i in range(1, 5)
    ] + [{"speaker": "b", "text": f"w{i}", "created_at": f"2026-10-{10 + i}", "priority": i} for i in range(5)]
    kept, dropped = common.cap_clips(rows, {**common.FILTERS, "max_clips_per_speaker": 3})
    a = [r for r in kept if r["speaker"] == "a"]
    assert [r["created_at"] for r in a] == ["2026-10-01", "2026-10-02"]  # first 2 attempts of the same prompt
    b = [r for r in kept if r["speaker"] == "b"]
    assert sorted(r["priority"] for r in b) == [2, 3, 4]  # cap keeps the highest priority
    assert {d["reason"] for d in dropped} == {"repeat_attempt", "speaker_cap"}


# ── splits ────────────────────────────────────────────────────────────────
def test_splits_shares_and_frozen():
    spk = {f"s{i}": ["north", "central", "south"][i % 3] for i in range(60)}
    first = common.assign_splits(spk, {})
    counts = {k: list(first.values()).count(k) for k in ("train", "val", "test")}
    assert counts == {"train": 42, "val": 9, "test": 9}
    for region in ("north", "central", "south"):  # each region is split too
        assert {first[s] for s, r in spk.items() if r == region} == {"train", "val", "test"}
    more = {**spk, **{f"n{i}": "south" for i in range(10)}}
    second = common.assign_splits(more, first)
    assert all(second[s] == first[s] for s in spk)  # nobody moves: the test set stays frozen


# ── labels ────────────────────────────────────────────────────────────────
ITEM = {
    "utt_id": "u1",
    "text": "think fast",
    "words": [{"text": "think", "phones": ["TH", "IH1", "NG", "K"]}, {"text": "fast", "phones": ["F", "AE1", "S", "T"]}],
}


def label(th=0, t_final=2, acc=6, total=7, unusable=False):
    if unusable:
        return {"unusable": True, "reason": "noise"}
    return {
        "words": [
            {"phones": [th, 2, 2, 2], "said": ["T", None, None, None] if th == 0 else [None] * 4, "accuracy": acc, "stress": 10, "total": acc},
            {"phones": [2, 2, 2, t_final], "said": [None] * 4, "accuracy": 10 if t_final == 2 else 7, "stress": 10, "total": 9},
        ],
        "utterance": {"accuracy": acc, "completeness": 10, "fluency": 8, "prosodic": 8, "total": total},
    }


def test_merge_and_gopt_arrays():
    m = common.merge_labels(ITEM, [label(), label(th=1, t_final=0, acc=8, total=9), label(unusable=True)])
    assert m["raters"] == 2 and m["text"] == "THINK FAST"
    assert m["words"][0]["phones-accuracy"] == [0.5, 2, 2, 2]
    assert m["words"][1]["phones-accuracy"][3] == 1.0
    assert m["accuracy"] == 7 and m["total"] == 8
    assert m["words"][0]["mispronunciations"] == [{"index": 0, "canonical-phone": "TH", "pronounced-phone": "T"}]
    assert common.merge_labels(ITEM, [label(unusable=True)]) is None

    index = json.load(open(os.path.join(SPEECH_APP, "app", "data", "gopt", "phone_index.json")))
    phn, word, utt, phones = common.to_gopt_labels(m, index)
    assert phn.shape == (50, 2) and word.shape == (50, 4) and utt.shape == (5,)
    assert phones == ["TH", "IH1", "NG", "K", "F", "AE1", "S", "T"]
    assert phn[0].tolist() == [index["TH"], 0.5] and phn[8].tolist() == [-1, -1]
    assert word[4].tolist()[3] == 1 and word[0].tolist()[3] == 0  # word index per phone
    assert utt.tolist() == [7, 10, 8, 8, 8]


def test_agreement():
    by = {f"u{i}": [label(th=i % 3, acc=4 + i % 5, total=4 + i % 5), label(th=i % 3, acc=4 + i % 5, total=5 + i % 5)] for i in range(10)}
    items = {u: ITEM for u in by}
    a = common.agreement(items, by)
    assert a["clips"] == 10 and a["phone_kappa"] == 1.0 and a["word_accuracy_pcc"] > 0.99


# ── label server rules ────────────────────────────────────────────────────
def test_label_validation_and_queue(tmp_path):
    import label_server as ls

    assert ls.validate(label(), ITEM) is None
    bad = label()
    bad["words"][0]["phones"][0] = 3
    assert "0, 1 or 2" in ls.validate(bad, ITEM)
    bad = label()
    bad["utterance"]["total"] = 11
    assert "0–10" in ls.validate(bad, ITEM)
    assert ls.validate({"unusable": True}, ITEM) is None

    rows = [{**ITEM, "utt_id": f"{i:08x}-aaaa", "region": "north" if i % 2 else "south", "priority": i, "created_at": str(i)} for i in range(20)]
    common.write_jsonl(str(tmp_path / "manifest.jsonl"), rows)
    store = ls.Store(str(tmp_path), double=0.5)
    doubles = [r["utt_id"] for r in rows if ls.is_double(r["utt_id"], 0.5)]
    assert 0 < len(doubles) < 20
    q = store.queue("co-lan")
    assert len(q) == 20 and store.items[q[0]]["priority"] >= store.items[q[1]]["priority"] - 1
    for utt in q:
        store.save("co-lan", utt, label())
    q2 = store.queue("thay-minh")
    assert sorted(q2) == sorted(doubles)  # the second rater only gets the double-check share
    assert store.queue("co-lan") == []
    s = store.stats()
    assert s["complete"] == 20 - len(doubles)


# ── quality plan (2026-10-12): splitting, near duplicates, capture rules, triage, cleanup ──
def test_chunk_words_splits_at_word_boundaries():
    words = [{"text": f"w{i}", "phones": ["P"] * 12} for i in range(6)]  # 72 phones
    sw = [{"text": f"w{i}", "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(6)]
    chunks = common.chunk_words(words, sw)
    assert [(c["first"], c["last"]) for c in chunks] == [(0, 3), (4, 5)]  # 48 + 24 phones
    assert chunks[0]["start"] == 0.0 and chunks[0]["end"] == 1.95  # w3 ends 1.9, w4 starts 2.0: cut at the middle
    assert chunks[1]["start"] == 1.95 and chunks[1]["end"] == 3.05
    assert common.chunk_words(words, sw[:5]) is None  # words don't line up
    assert common.chunk_words(words, [{**w, "start": None} for w in sw]) is None


def test_near_duplicates():
    a = speechlike(2.0, 1)
    env = common.envelope(a)
    same = common.envelope(np.concatenate([np.zeros(480, np.float32), a])[: len(a)])  # 30 ms later
    other = common.envelope(speechlike(2.0, 2) * np.linspace(0.2, 1, 32000, dtype=np.float32))
    assert common.near_duplicate(env, same) and not common.near_duplicate(env, other)
    assert not common.near_duplicate(env, common.envelope(speechlike(3.0, 1)))
    rows = [{"utt_id": u, "speaker": "d1", "text": "think", "priority": p, "created_at": c} for u, p, c in (("a", 1, "1"), ("b", 3, "2"), ("c", 1, "3"))]
    kept, dropped = common.drop_near_duplicates(rows, {"a": env, "b": same, "c": other})
    assert [r["utt_id"] for r in kept] == ["b", "c"] and dropped[0]["utt_id"] == "a"  # the higher priority one stays


def test_policy_matches_backend_rules():
    # the same cases as donation-policy.spec.ts
    assert common.has_hard_ipa("/θɪŋk/") and common.has_hard_ipa("/ˈmeʒ.ər/") and common.has_hard_ipa("/test/")
    assert not common.has_hard_ipa("/ˈmɪt.ɪ.ɡeɪt/") and not common.has_hard_ipa("/siː/") and not common.has_hard_ipa(None)
    ok = {"total": 90, "heard_text": "I think so", "duration_ms": 1500, "voiced_ms": 900}
    assert common.policy_gate("sentence", "I think so.", ok) is None
    assert common.policy_gate("sentence", "I think so.", {**ok, "voiced_ms": 499}) == "too_quiet"
    assert common.policy_gate("sentence", "I think so.", {**ok, "heard_text": "the weather is nice"}) == "wrong_prompt"
    assert common.policy_gate("word", "think", {"status": "other_word"}) == "wrong_prompt"
    assert common.useful_reason("sentence", None, {"total": 95, "words": [{"status": "missing"}]}) == "flagged"
    assert common.useful_reason("sentence", None, {"total": 95, "gopt": {"total": 70}}) == "disagree"
    assert common.useful_reason("sentence", None, {"total": 85}) == "uncertain"
    assert common.useful_reason("word", "/θɪŋk/", {"total": 95}) == "hard_sound"
    assert common.useful_reason("word", "/siː/", {"total": 95}) is None
    assert common.vn_day("2026-10-12T16:59:00+00:00") == "2026-10-12" and common.vn_day("2026-10-12T17:00:00Z") == "2026-10-13"


def test_apply_policy_caps_sampling_and_quota():
    def rec(i, **kw):
        base = {"key": f"donations/d1/2026-10/k{i:03d}", "speaker": "d1", "kind": "word", "text": "see", "target_ipa": "/siː/",
                "scores": {"status": "ok", "total": 60}, "region": "north", "created_at": f"2026-10-01T{i // 60:02d}:{i % 60:02d}:00Z"}
        return {**base, **kw}

    out = common.apply_policy([rec(0), rec(1), rec(2)])
    assert [d for d, _ in out.values()] == ["keep", "keep", "drop"] and out[rec(2)["key"]][1] == "repeat_attempt"
    many = [rec(i, text=f"word{i}") for i in range(25)]
    out = common.apply_policy(many)
    assert sum(d == "keep" for d, _ in out.values()) == 20 and out[many[-1]["key"]] == ("drop", "daily_cap")
    easy = [rec(i, text=f"word{i}", speaker=f"s{i}", scores={"status": "ok", "total": 98}) for i in range(500)]
    kept = sum(d == "keep" for d, _ in common.apply_policy(easy).values())
    assert 70 < kept < 130  # about 1 in 5
    assert common.apply_policy(easy) == common.apply_policy(easy)  # the same every run
    crowd = [rec(i, speaker=f"s{i}") for i in range(35)]
    out = common.apply_policy(crowd)
    assert sum(d == "keep" for d, _ in out.values()) == 30 and out[crowd[-1]["key"]] == ("drop", "region_quota")
    flagged = rec(99, speaker="s99", scores={"status": "ok", "total": 95, "syllables": [{"wobbly": True}]})
    assert common.apply_policy(crowd + [flagged])[flagged["key"]] == ("keep", "flagged")  # past the quota
    assert common.apply_policy([rec(0, kept_reason="sample")])[rec(0)["key"]] == ("keep", "sample")  # the backend already chose


def test_triage_store(tmp_path):
    import label_server as ls

    rows = [{**ITEM, "utt_id": f"{i:08x}-aaaa" + ("-p1" if i == 3 else ""), "region": "north", "priority": i, "created_at": str(i)} for i in range(4)]
    common.write_jsonl(str(tmp_path / "manifest.jsonl"), rows)
    assert ls.UTT_RE.match("00000003-aaaa-p1")
    store = ls.Store(str(tmp_path), double=0.0)
    q = store.triage_queue()
    assert len(q) == 4
    store.save_triage("co-lan", q[0], "drop", "noise")
    store.save_triage("co-lan", q[1], "keep", None)
    assert store.triage_queue() == q[2:]
    assert q[0] not in store.queue("co-lan") and q[1] in store.queue("co-lan")
    again = ls.Store(str(tmp_path), double=0.0)  # saved to triage.json
    assert q[0] not in again.items and again.triage[q[0]]["reason"] == "noise"


def test_cleanup_plan(tmp_path):
    import cleanup_donations as cd

    work = tmp_path
    (work / "meta").mkdir()

    def add(uid, text, total=60, kept_reason=None, when="2026-10-01T00:00:00+00:00", donor="d1"):
        meta = {"kind": "word", "text": text, "target_ipa": "/siː/", "scores": {"status": "ok", "total": total}, "region": "north"}
        (work / "meta" / f"{uid}.json").write_text(json.dumps(meta))
        return {"object_key": f"donations/{donor}/2026-10/{uid}", "donor_code": donor, "kind": "word", "created_at": when, "kept_reason": kept_reason}

    db = [
        add("u-keep", "see"),                                   # uncertain, in the manifest
        add("u-easy", "sea", total=99),                         # clear pass, maybe not sampled
        add("u-silent", "tea"),                                 # the export found it silent
        add("u-triaged", "key"),                                # dropped in triage
        add("u-labelled", "bee", total=99),                     # labelled: never deleted
        add("u-gone", "me", donor="gone"),                      # donor queued for deletion
        {"object_key": "donations/d1/2026-10/u-new", "donor_code": "d1", "kind": "word", "created_at": "2026-10-02T00:00:00+00:00", "kept_reason": None},
    ]
    common.write_jsonl(str(work / "manifest.jsonl"), [{"utt_id": "u-keep"}, {"utt_id": "u-triaged"}, {"utt_id": "u-labelled"}])
    common.write_jsonl(str(work / "rejected.jsonl"), [{"utt_id": "u-silent", "reason": "silent"}])
    (work / "triage.json").write_text(json.dumps({"u-triaged": {"decision": "drop", "reason": "noise"}}))
    (work / "labels" / "co-lan").mkdir(parents=True)
    (work / "labels" / "co-lan" / "u-labelled.json").write_text("{}")

    p = cd.plan(str(work), db, {"gone"})
    key = lambda u, d="d1": f"donations/{d}/2026-10/{u}"  # noqa: E731
    assert p["keep"][key("u-keep")] == "uncertain"
    assert p["delete"][key("u-silent")] == "silent"
    assert p["delete"][key("u-triaged")] == "triage_noise"
    assert key("u-labelled") in p["keep"]
    assert key("u-gone", "gone") not in p["delete"] and p["skipped_gone"] == 1
    assert p["not_exported"] == 1  # u-new: run export first
    easy = common.apply_policy([{"key": key("u-easy"), "speaker": "d1", "kind": "word", "text": "sea", "target_ipa": "/siː/",
                                 "scores": {"status": "ok", "total": 99}, "region": "north", "created_at": "2026-10-01T00:00:00+00:00"}])[key("u-easy")]
    assert (key("u-easy") in p["delete"]) == (easy[0] == "drop")
    assert "would delete" in cd.report(p, str(work))


# ── end to end: bucket mirror → manifest → labels → GOPT arrays ───────────
def test_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    if not os.path.exists(os.path.join(SPEECH_APP, "app", "phones.py")):
        pytest.skip("speech app not found (set SPEECH_APP)")
    import base64

    import build_gopt_data
    import export_donations

    bucket = tmp_path / "bucket"
    clips = [
        ("d1", "north", "sentence", "We call it bear", speechlike(2.0, 1)),
        ("d1", "north", "word", "think", speechlike(1.0, 2)),
        ("d2", "south", "sentence", "We call it bear", speechlike(2.0, 3)),
        ("d3", "central", "word", "think", np.zeros(16000, np.float32)),  # silent: rejected
        ("gone", "south", "word", "fast", speechlike(1.0, 4)),  # donor deleted their recordings
    ]
    for i, (donor, region, kind, text, audio) in enumerate(clips):
        prefix = bucket / "donations" / donor / "2026-10" / f"0000000{i}-aaaa-bbbb-cccc-dddddddddddd"
        prefix.parent.mkdir(parents=True, exist_ok=True)
        meta = {"donor_code": donor, "kind": kind, "text": text, "region": region, "device": "phone",
                "scores": {"total": 70, "heard_text": text.lower(), "status": "ok"}, "created_at": f"2026-10-0{i + 1}T00:00:00Z",
                "text_version": "2026-10-v1"}
        (prefix.parent / (prefix.name + ".json.enc")).write_bytes(common.encrypt(json.dumps(meta).encode(), KEY))
        (prefix.parent / (prefix.name + ".audio.enc")).write_bytes(common.encrypt(wav_bytes(audio), KEY))

    work = tmp_path / "work"
    (work / "audio").mkdir(parents=True)
    (work / "audio" / "old-withdrawn.wav").write_bytes(b"x")  # a local copy that must be purged
    monkeypatch.setenv("VOICE_DONATION_KEY", base64.b64encode(KEY).decode())
    listed = {f"donations/{d}/2026-10/0000000{i}-aaaa-bbbb-cccc-dddddddddddd" for i, (d, *_rest) in enumerate(clips)}
    monkeypatch.setattr(export_donations, "allowed_prefixes", lambda url: (listed, {"gone"}))
    monkeypatch.setattr(sys, "argv", ["x", "--work", str(work), "--source", f"dir:{bucket}", "--db-url", "postgres://test", "--speech-app", SPEECH_APP])
    export_donations.main()

    kept = common.read_jsonl(str(work / "manifest.jsonl"))
    rejected = common.read_jsonl(str(work / "rejected.jsonl"))
    assert {r["speaker"] for r in kept} == {"d1", "d2"} and len(kept) == 3
    assert [r["reason"] for r in rejected] == ["silent"]
    assert not (work / "audio" / "old-withdrawn.wav").exists()
    assert not any("gone" in f for f in os.listdir(work / "meta"))
    s = next(r for r in kept if r["kind"] == "sentence")
    assert [w["text"] for w in s["words"]] == ["We", "call", "it", "bear"] and s["words"][0]["phones"] == ["W", "IY1"]

    # label every kept clip, then build
    for r in kept:
        d = work / "labels" / "co-lan"
        d.mkdir(parents=True, exist_ok=True)
        lb = {"words": [{"phones": [2] * len(w["phones"]), "said": [None] * len(w["phones"]), "accuracy": 9, "stress": 10, "total": 9} for w in r["words"]],
              "utterance": {"accuracy": 9, "completeness": 10, "fluency": 9, "prosodic": 9, "total": 9}}
        (d / f"{r['utt_id']}.json").write_text(json.dumps(lb))
    gopt = tmp_path / "gopt"
    calls = []

    def fake(audio, phones):
        calls.append(len(phones))
        return np.ones((len(phones), 84), np.float32), True

    args = types.SimpleNamespace(work=str(work), name="vn", gopt_dir=str(gopt), speech_app=SPEECH_APP, with_so762=False, vn_repeat=2, final=False)
    meta = build_gopt_data.build(args, featurize=fake)
    out = gopt / "data" / "seq_data_vn"
    tr = np.load(out / "tr_feat.npy")
    assert tr.shape[1:] == (50, 84) and np.load(out / "tr_label_phn.npy").shape[1:] == (50, 2)
    assert sum(meta["clips_used"].values()) == 3 and len(calls) == 3
    assert json.load(open(out / "norm.json"))["std"] >= 0
    splits = json.load(open(work / "splits.json"))
    assert set(splits) == {"d1", "d2"}
    build_gopt_data.build(args, featurize=fake)  # second run: features come from the cache
    assert len(calls) == 3
    assert json.load(open(work / "splits.json")) == splits


def test_export_splits_long_sentences_and_drops_duplicates(tmp_path, monkeypatch):
    if not os.path.exists(os.path.join(SPEECH_APP, "app", "phones.py")):
        pytest.skip("speech app not found (set SPEECH_APP)")
    import base64

    import export_donations

    long_text = "The quick brown fox jumps over the lazy dog while the small black cat watches from the garden wall"
    n = len(long_text.split())
    sw = [{"index": i, "text": w, "score": 80, "status": "ok", "start": round(i * 0.4 + 0.1, 2), "end": round(i * 0.4 + 0.4, 2)}
          for i, w in enumerate(long_text.split())]
    bucket = tmp_path / "bucket"
    dup = speechlike(2.0, 7)
    clips = [
        ("d1", "sentence", long_text, speechlike(n * 0.4 + 0.3, 5), {"total": 70, "heard_text": long_text.lower(), "words": sw}),
        ("d2", "word", "think", dup, {"status": "ok", "total": 70}),
        ("d2", "word", "think", dup.copy(), {"status": "ok", "total": 70}),  # the same recording uploaded twice
    ]
    for i, (donor, kind, text, audio, scores) in enumerate(clips):
        prefix = bucket / "donations" / donor / "2026-10" / f"0000000{i}-aaaa-bbbb-cccc-dddddddddddd"
        prefix.parent.mkdir(parents=True, exist_ok=True)
        meta = {"donor_code": donor, "kind": kind, "text": text, "region": "south", "scores": scores,
                "created_at": f"2026-10-0{i + 1}T00:00:00Z", "kept_reason": "uncertain"}
        (prefix.parent / (prefix.name + ".json.enc")).write_bytes(common.encrypt(json.dumps(meta).encode(), KEY))
        (prefix.parent / (prefix.name + ".audio.enc")).write_bytes(common.encrypt(wav_bytes(audio), KEY))
    work = tmp_path / "work"
    monkeypatch.setenv("VOICE_DONATION_KEY", base64.b64encode(KEY).decode())
    monkeypatch.setattr(sys, "argv", ["x", "--work", str(work), "--source", f"dir:{bucket}", "--no-db", "--speech-app", SPEECH_APP])
    export_donations.main()
    kept = common.read_jsonl(str(work / "manifest.jsonl"))
    rejected = common.read_jsonl(str(work / "rejected.jsonl"))
    parts = [r for r in kept if r.get("parent")]
    assert len(parts) >= 2 and all(sum(len(w["phones"]) for w in r["words"]) <= 50 for r in parts)
    assert " ".join(r["text"] for r in sorted(parts, key=lambda r: r["utt_id"])) == long_text
    assert all((work / r["audio"]).exists() for r in parts)
    assert [r["reason"] for r in rejected] == ["near_duplicate"]
    assert "kept because: uncertain" in (work / "summary.txt").read_text()
    # a second run keeps the parts' audio (they belong to a recording that is still allowed)
    export_donations.main()
    assert all((work / r["audio"]).exists() for r in parts)


def test_cleanup_apply_deletes_exactly_the_planned_keys(tmp_path, monkeypatch):
    import cleanup_donations as cd
    from export_donations import DirSource

    bucket, work = tmp_path / "bucket", tmp_path / "work"
    for u in ("a", "b"):
        d = bucket / "donations" / "d1" / "2026-10"
        d.mkdir(parents=True, exist_ok=True)
        for s in cd.SUFFIXES:
            (d / (u + s)).write_bytes(b"x")
    (work / "audio").mkdir(parents=True)
    (work / "audio" / "a.wav").write_bytes(b"x")
    (work / "audio" / "b-p1.wav").write_bytes(b"x")
    sql = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, q, params=None):
            sql.append((q.split()[0], params))

    monkeypatch.setitem(sys.modules, "psycopg", types.SimpleNamespace(connect=lambda url: Conn()))
    a, b = "donations/d1/2026-10/a", "donations/d1/2026-10/b"
    p = {"delete": {b: "silent"}, "keep": {a: "uncertain"},
         "records": {a: {"text": "See!", "region": "north", "speaker": "d1"}, b: {"text": "x", "region": None, "speaker": "d1"}}}
    cd.apply(p, str(work), "postgres://test", DirSource(str(bucket)))
    assert sorted(os.listdir(bucket / "donations" / "d1" / "2026-10")) == ["a.audio.enc", "a.json.enc"]
    assert sql[0] == ("delete", ([b],)) and sql[1] == ("update", ("see", "north", "uncertain", a))
    assert os.listdir(work / "audio") == ["a.wav"]  # b's local part went too
    assert json.loads((work / "cleanup-log.jsonl").read_text())["reason"] == "silent"
