"""Dygo scorer vs GOPT on the same 500 speechocean762 test utterances (every 5th).
Run in the GOPT container:  python benchmark/compare.py exp/<run-dir>
Human labels: benchmark/speechocean762/scores.json (word accuracy 0-10, utterance accuracy 0-10)."""
import json, sys, numpy as np
exp = sys.argv[1]
here = __file__.rsplit("/", 1)[0]
sc = json.load(open(f"{here}/speechocean762/scores.json"))
# GOPT's test rows follow the Kaldi key order, NOT wav.scp order (they differ after the first 100 utterances).
utts = []
for k in open(f"{here}/../data/raw_kaldi_gop/librispeech/te_keys_phn.csv").read().split():
    u = k.split(".")[0]
    if not utts or utts[-1] != u: utts.append(u)
sub = set(open(f"{here}/subset.txt").read().split())  # the same 500 utterances Dygo was scored on
assert len(utts) == 2500 and len(sub) == 500 and sub <= set(utts)
pcc = lambda a, b: float(np.corrcoef(a, b)[0, 1])

def auc_low(scores, labels):  # AUC of "low score => mispronounced"
    s = np.array(scores, float); l = np.array(labels)
    r = np.empty(len(s)); r[s.argsort()] = np.arange(1, len(s) + 1)
    p = l.sum(); n = len(l) - p
    return float(1 - (r[l == 1].sum() - p * (p + 1) / 2) / (p * n))

# --- GOPT (word preds are in utterance order, one row per word: acc, stress, total) ---
wp = np.load(f"{exp}/preds/word_pred.npy"); wt = np.load(f"{exp}/preds/word_target.npy")
up = np.load(f"{exp}/preds/utt_pred.npy"); ut = np.load(f"{exp}/preds/utt_target.npy")
counts = [len(sc[u]["words"]) for u in utts]
assert sum(counts) == len(wp), (sum(counts), len(wp))
off = np.concatenate([[0], np.cumsum(counts)])
idx = [j for i, u in enumerate(utts) if u in sub for j in range(off[i], off[i + 1])]
sel = [i for i, u in enumerate(utts) if u in sub]
g_w, h_w = wp[idx, 0], wt[idx, 0]          # GOPT word accuracy vs its label (human acc, scaled)
print("GOPT  (500 utts, %d words)" % len(idx))
print("  word accuracy PCC       : %.3f" % pcc(g_w, h_w))
print("  utt accuracy PCC        : %.3f" % pcc(up[sel, 0], ut[sel, 0]))
print("  utt total PCC           : %.3f" % pcc(up[sel, 4], ut[sel, 4]))
thr = 5 * h_w.max() / 10   # labels are human acc rescaled (max 10 -> h_w.max()); acc <= 5 => mispronounced
lab = (h_w <= thr + 1e-6).astype(int)
print("  mispronounced-word AUC  : %.3f   (%d of %d words)" % (auc_low(g_w, lab), lab.sum(), len(lab)))
print("  full 2500-utt word PCC  : %.3f   utt total PCC: %.3f" % (pcc(wp[:, 0], wt[:, 0]), pcc(up[:, 4], ut[:, 4])))

# --- Dygo (benchmark/dygo_out.json, from dygo_eval.py) ---
out = [o for o in json.load(open(f"{here}/dygo_out.json")) if "error" not in o]
W = [s for o in out for s in o["scores"]]; H = [w["accuracy"] for o in out for w in sc[o["utt"]]["words"]]
UT = [o["total"] for o in out]; UH = [sc[o["utt"]]["accuracy"] for o in out]
lab = [1 if h <= 5 else 0 for h in H]
print("Dygo  (500 utts, %d words)" % len(W))
print("  word accuracy PCC       : %.3f" % pcc(W, H))
print("  utt total vs human acc  : %.3f" % pcc(UT, UH))
print("  mispronounced-word AUC  : %.3f   (%d of %d words)" % (auc_low(W, lab), sum(lab), len(lab)))
