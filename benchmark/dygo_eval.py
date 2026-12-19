import json, sys, time
sys.path.insert(0, "/srv")
from app.scorer import Scorer, decode
D = "/data/speechocean762"
sub = [l.strip() for l in open("/bench/subset.txt")]
wav = dict(l.split() for l in open(f"{D}/test/wav.scp"))
text = {k: v["text"] for k, v in json.load(open(f"{D}/resource/scores.json")).items()}
sc = Scorer(); out = []
for u in sub:
    try:
        pcm = decode(open(f"{D}/{wav[u]}", "rb").read())
        t = time.time(); r = sc.check(pcm, text[u].lower(), None); dt = time.time() - t
        out.append({"utt": u, "latency_s": round(dt, 3), "total": r["total"], "words": [w["text"] for w in r["words"]],
                    "scores": [w["score"] for w in r["words"]], "status": [w["status"] for w in r["words"]]})
    except Exception as e:
        out.append({"utt": u, "error": str(e)})
json.dump(out, open("/bench/dygo_out.json", "w"))
print("done", len(out))
