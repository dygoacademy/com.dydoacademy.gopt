import json, numpy as np, statistics as st
out=json.load(open('/bench/dygo_out.json')); sc=json.load(open('/data/speechocean762/resource/scores.json'))
err=[o for o in out if 'error' in o]; ok=[o for o in out if 'error' not in o]
print("utts",len(out),"errors",len(err),[e['error'] for e in err[:3]])
pcc=lambda a,b: float(np.corrcoef(a,b)[0,1])
W,H,U,UH,UT=[],[],[],[],[]; mis=0
for o in ok:
    h=sc[o['utt']]; hw=h['words']
    if len(hw)!=len(o['scores']): mis+=1; continue
    for w,s in zip(hw,o['scores']): W.append(s); H.append(w['accuracy'])
    U.append(np.mean(o['scores'])); UT.append(o['total']); UH.append(h['accuracy'])
print("aligned utts",len(U),"skipped (word-count mismatch)",mis,"words",len(W))
print("word-level PCC (Dygo word score vs human word accuracy):",round(pcc(W,H),3))
print("utt-level PCC (mean word score vs human accuracy):",round(pcc(U,UH),3))
print("utt-level PCC (Dygo total vs human accuracy):",round(pcc(UT,UH),3))
s=np.array(W,float); l=np.array([1 if h<=5 else 0 for h in H])
ranks=np.empty(len(s)); ranks[s.argsort()]=np.arange(1,len(s)+1)
npos=l.sum(); nneg=len(l)-npos
auc=1-((ranks[l==1].sum()-npos*(npos+1)/2)/(npos*nneg))
print("mispronounced words (human acc<=5):",int(npos),"of",len(l),"| AUC low-score detects them:",round(float(auc),3))
lat=[o['latency_s'] for o in ok]; print("latency median %.2fs p95 %.2fs"%(st.median(lat),np.percentile(lat,95)))
sts=[x for o in ok for x in o['status']]; print({k:sts.count(k) for k in set(sts)})
