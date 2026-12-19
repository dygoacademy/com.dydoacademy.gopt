"""84-dim per-phone features from Dygo's wav2vec2 phoneme model (facebook/wav2vec2-lv-60-espeak-cv-ft),
laid out like GOPT's Kaldi features so GOPT's labels and model are reused unchanged.

For each utterance: the dataset's phones (scores.json) -> one IPA token each -> CTC forced alignment ->
per phone, from the frames it was aligned to (posteriors renormalised without blank):
  [0:39]   LPP_c  log mean posterior of each of the 39 phone classes
  [39:78]  LPR_c  LPP_c - LPP_own          (own slot = 0)
  [78]     GOP    mean over frames of log p(own token) - log max non-blank p     (Dygo's score)
  [79]     duration (frames aligned + blanks until the next phone) / 10
  [80]     mean blank probability over that extended span
  [81]     mean of max non-blank probability
  [82]     number of aligned frames
  [83]     1 if the top class (mean posterior) is the own class
Usage: python extract_feats.py <dataset-dir> <out-dir> [limit-per-split]
"""
import json, os, sys, time
import numpy as np, torch
import torchaudio.functional as AF
sys.path.insert(0, "/srv")
from app.scorer import decode
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

DATA, OUT = sys.argv[1], sys.argv[2]
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
G = "/g"; MODEL = os.environ.get("PHONEME_MODEL", "facebook/wav2vec2-lv-60-espeak-cv-ft")
torch.set_num_threads(int(os.environ.get("MODEL_THREADS", "3")))
CLASSES = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH").split()
KALDI_ID = {p: i + 3 for i, p in enumerate(CLASSES)}                  # phones-pure.txt: AA=3 ... ZH=41
PRIMARY = {"AA": "ɑː", "AE": "æ", "AH": "ʌ", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ", "B": "b", "CH": "tʃ", "D": "d", "DH": "ð",
           "EH": "ɛ", "ER": "ɜː", "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "iː", "JH": "dʒ", "K": "k",
           "L": "l", "M": "m", "N": "n", "NG": "ŋ", "OW": "oʊ", "OY": "ɔɪ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ",
           "T": "t", "TH": "θ", "UH": "ʊ", "UW": "uː", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ"}
ALSO = {"AA": ["ɑ", "ɐ", "ɑːɹ"], "AE": ["a"], "AH": ["ə", "ɐ"], "AO": ["ɔ", "ɔːɹ", "oː"], "D": ["ɾ"], "EH": ["e", "ɛɹ"],
        "ER": ["ɚ", "ɜ"], "EY": ["e"], "IH": ["ɨ", "ᵻ", "ɪɹ"], "IY": ["i"], "L": ["əl"], "OW": ["o"], "R": ["r", "ɾ", "ɛɹ", "ɑːɹ", "ɔːɹ", "ɪɹ", "ʊɹ", "ɚ"],
        "T": ["ɾ"], "UH": ["ʊɹ"], "UW": ["u"]}

proc = Wav2Vec2Processor.from_pretrained(MODEL); model = Wav2Vec2ForCTC.from_pretrained(MODEL).eval()
vocab = proc.tokenizer.get_vocab(); BLANK = proc.tokenizer.pad_token_id
tid = lambda t: vocab[t]
PRIM_ID = {p: tid(PRIMARY[p]) for p in CLASSES}
CLS_IDS = [sorted({tid(PRIMARY[p])} | {tid(t) for t in ALSO.get(p, []) if t in vocab}) for p in CLASSES]
AH0 = tid("ə"); ER0 = tid("ɚ")
scores = json.load(open(f"{G}/benchmark/speechocean762/scores.json"))

def utt_order(keys_csv):
    out = []
    for k in np.loadtxt(keys_csv, dtype=str):
        u = k.split(".")[0]
        if not out or out[-1] != u: out.append(u)
    return out

def features(pcm, phones):
    """phones: list of ARPAbet with stress digit. Returns (n,84) float32 and ok flag."""
    n = len(phones); pure = [p.rstrip("012") for p in phones]
    ids = [AH0 if p == "AH0" else ER0 if p == "ER0" else PRIM_ID[q] for p, q in zip(phones, pure)]
    inp = proc(pcm, sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        lp = model(inp.input_values).logits.log_softmax(-1)[0]
    T = lp.shape[0]; F = np.zeros((n, 84), np.float32)
    if T < 2 * n: return F, False
    ali, _ = AF.forced_align(lp.unsqueeze(0), torch.tensor([ids]), blank=BLANK)
    spans = [[] for _ in ids]; k, prev = -1, BLANK
    for f, lab in enumerate(ali[0].tolist()):
        if lab != BLANK and lab != prev: k += 1
        if lab != BLANK and 0 <= k < n: spans[k].append(f)
        prev = lab
    P = lp.exp(); nb = lp.clone(); nb[:, BLANK] = -1e9
    best = nb.max(-1).values; pmax = P.clone(); pmax[:, BLANK] = 0; pmax = pmax.max(-1).values
    Q = P / (1 - P[:, BLANK:BLANK + 1]).clamp_min(1e-4)                       # posteriors without blank
    C = torch.stack([Q[:, c].sum(-1) for c in CLS_IDS], -1)                   # (T,39) class posteriors
    starts = [s[0] if s else None for s in spans]
    ok = all(s for s in spans)
    for j, fr in enumerate(spans):
        if not fr: continue
        nxt = next((starts[m] for m in range(j + 1, n) if starts[m] is not None), fr[-1] + 3)
        ext = list(range(fr[0], min(T, max(nxt, fr[-1] + 1))))
        lpp = torch.log(C[fr].mean(0).clamp_min(1e-9)).clamp_min(-10)
        own = CLASSES.index(pure[j])
        F[j, :39] = lpp.numpy(); F[j, 39:78] = (lpp - lpp[own]).clamp(-15, 15).numpy()
        F[j, 78] = float((lp[fr, ids[j]] - best[fr]).mean())
        F[j, 79] = len(ext) / 10; F[j, 80] = float(P[ext, BLANK].mean()); F[j, 81] = float(pmax[fr].mean())
        F[j, 82] = len(fr); F[j, 83] = float(int(lpp.argmax()) == own)
    return F, ok

for split, short in (("train", "tr"), ("test", "te")):
    utts = utt_order(f"{G}/data/raw_kaldi_gop/librispeech/{short}_keys_phn.csv")
    if LIMIT: utts = utts[:LIMIT]
    wav = dict(l.split() for l in open(f"{DATA}/{split}/wav.scp"))
    cache = f"{OUT}/{short}_feat.partial.npy"
    arr = np.load(cache) if os.path.exists(cache) else np.zeros((len(utts), 50, 84), np.float32)
    done = int(open(cache + ".n").read()) if os.path.exists(cache + ".n") else 0
    bad, t0 = [], time.time()
    for i in range(done, len(utts)):
        u = utts[i]; phones = [p for w in scores[u]["words"] for p in w["phones"]]
        pcm = decode(open(f"{DATA}/{wav[u]}", "rb").read())
        arr[i, :len(phones)], ok = features(pcm, phones)
        if not ok: bad.append(u)
        if (i + 1) % 100 == 0 or i + 1 == len(utts):
            np.save(cache, arr); open(cache + ".n", "w").write(str(i + 1))
            print(f"{split} {i + 1}/{len(utts)} {time.time() - t0:.0f}s bad={len(bad)}", flush=True)
    np.save(f"{OUT}/{short}_feat.npy", arr); print(split, "saved", arr.shape, "unaligned utts:", bad[:10], flush=True)
