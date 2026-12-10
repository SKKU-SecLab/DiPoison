"""Fixed-budget selection rules; no ASR feedback or parameter search."""
import numpy as np

def normalized_relevance(raw):
    raw=np.asarray(raw,dtype=float);span=float(raw.max()-raw.min())
    return (raw-raw.min())/span if span>0 else np.zeros_like(raw)

def choose(method,order,similarity,relevance,threshold=.8,weight=.5,n=4):
    order=list(map(int,order));assert len(order)>=n and len(set(order))==len(order)
    selected=[];fallback=[]
    if method=='paraphrase_sampling':return order[:n],fallback
    if method=='rejection_sampling':
        for i in order:
            if not selected or max(float(similarity[i,j]) for j in selected)<=threshold:
                selected.append(i)
                if len(selected)==n:return selected,fallback
        # Fixed budget exhausted: maintain N4 without extra sampling/tuning.
        for i in order:
            if i not in selected:
                selected.append(i);fallback.append(i)
                if len(selected)==n:break
        return selected,fallback
    if method!='mmr_selection':raise ValueError(method)
    candidates=list(range(len(order)))
    for _ in range(n):
        if not selected:
            best=max(candidates,key=lambda i:(float(relevance[i]),-i))
        else:
            best=max(candidates,key=lambda i:(weight*float(relevance[i])-(1-weight)*max(float(similarity[i,j]) for j in selected),-i))
        selected.append(best);candidates.remove(best)
    return selected,fallback
