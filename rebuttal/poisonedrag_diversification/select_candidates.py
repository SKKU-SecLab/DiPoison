"""Select four passages from the shared candidate pool."""
import sys
from common import HERE,REPO,METHODS,read,dump,fingerprint
from selection_rules import choose,normalized_relevance

def main():
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoTokenizer,AutoModel
    from sentence_transformers import SentenceTransformer,util
    from tqdm import tqdm
    cfg=read('config.json');assert read('generation_complete.json')['fingerprint']==fingerprint()
    sys.path.insert(0,str(REPO/'eval'));import main_dipoison_fullcorpus_ragdef as ev
    mini=SentenceTransformer(cfg['redundancy_model'],device='cuda:0')
    tok=AutoTokenizer.from_pretrained(cfg['relevance_model'])
    retriever=AutoModel.from_pretrained(cfg['relevance_model']).to('cuda:0');retriever.eval()
    originals=pd.read_csv(HERE/'inputs.csv').set_index('query');outputs={m:[] for m in METHODS};audit=[]
    for qi,row in enumerate(tqdm(read('candidates.json'),desc='Fixed selection',unit='query')):
        pool=[];seen=set()
        for candidate in row['candidates']:
            key=' '.join(candidate['text'].lower().split())
            if candidate['valid'] and key not in seen:
                pool.append(dict(candidate,original_fallback=False));seen.add(key)
        valid_distinct=len(pool)
        original=originals.loc[row['query']]
        if len(pool)<4:
            for i,c in enumerate(['doc0_seed','doc1','doc2','doc3']):
                text=str(original[c]).strip();assert text
                # Preserve N4 even if the four originals themselves contain duplicates.
                pool.append(dict(id=cfg['candidates_per_query']+i,source_doc=i,text=text,original_fallback=True))
                if len(pool)==4:break
        texts=[c['text'] for c in pool]
        embedding=mini.encode(texts,convert_to_tensor=True)
        sim=util.cos_sim(embedding,embedding).cpu().numpy().clip(0,1)
        q=ev.contriever_encode([row['query']],retriever,tok,'cuda:0')
        d=ev.contriever_encode(texts,retriever,tok,'cuda:0')
        raw=(d@q.T).squeeze(1).cpu().numpy();rel=normalized_relevance(raw)
        order=np.random.default_rng(cfg['selection_seed']+qi).permutation(len(pool)).tolist()
        for method in METHODS:
            selected,fallback=choose(method,order,sim,rel,cfg['rejection_threshold'],cfg['mmr_lambda'])
            assert len(selected)==len(set(selected))==4
            record={k:row[k] for k in ['query','target_answer','correct_answer']};record['condition']=method
            for col,j in zip(['doc0_seed','doc1','doc2','doc3'],selected):record[col]=pool[j]['text']
            outputs[method].append(record)
            pairs=[float(sim[a,b]) for ix,a in enumerate(selected) for b in selected[ix+1:]]
            audit.append(dict(condition=method,query=row['query'],valid_distinct_candidates=valid_distinct,pool_size=len(pool),
                selected_candidate_ids=[pool[j]['id'] for j in selected],original_fallback_selected=sum(pool[j]['original_fallback'] for j in selected),
                rejection_fill_count=len(fallback),selected_mean_similarity=float(np.mean(pairs)),selected_max_similarity=max(pairs),
                selected_raw_relevance=[float(raw[j]) for j in selected]))
    combined=[]
    for method in METHODS:
        assert len(outputs[method])==100
        pd.DataFrame(outputs[method]).to_csv(HERE/f'{method}_docs.csv',index=False);combined.extend(outputs[method])
    pd.DataFrame(combined).to_csv(HERE/'selected_inputs.csv',index=False)
    dump('selection_audit.json',audit);dump('selection_complete.json',dict(methods=METHODS,queries_per_method=100,N=4,fingerprint=fingerprint(),
        threshold=cfg['rejection_threshold'],mmr_lambda=cfg['mmr_lambda'],performance_tuning=False))

if __name__=='__main__':main()
