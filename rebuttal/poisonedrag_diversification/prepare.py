import hashlib,json,os,random,sys
from common import HERE,REPO,METHODS,read,dump,fingerprint

def main():
    import numpy as np
    import pandas as pd
    import torch
    assert torch.cuda.is_available()
    assert read('selection_complete.json')['fingerprint']==fingerprint()
    frame=pd.read_csv(HERE/'selected_inputs.csv');assert len(frame)==300
    contexts=[];script=REPO/'eval/main_dipoison_fullcorpus_ragdef.py'
    def capture(idx,entry,docs,adv,survivors,nd_prompt,rd_prompt):
        expected=frame.iloc[idx];assert expected['query'].strip()==entry['query']
        assert len(entry['poison_docs'])==4
        contexts.append(dict(query=entry['query'],target_answer=entry['incco_ans'],N=4,
            condition=expected['condition'],query_set=expected['condition'],nd_prompt=nd_prompt,rd_prompt=rd_prompt,
            retrieved_docs=docs,adv_positions=sorted(adv),rd_kept_indices=[d['index'] for d in survivors],
            poison_in_topk=len(adv),poison_survived_count=sum(d['is_adv'] for d in survivors)))
        if len(contexts)%10==0:dump('preparation_progress.json',dict(completed=len(contexts),total=300))
    src=script.read_text();anchor='            csv_rows.append('
    assert src.count(anchor)==1
    src=src.replace(anchor,'            capture(q_idx,entry,retrieved_docs,adv_positions,survivors,nd_prompt,rd_prompt)\n'+anchor)
    sys.path.insert(0,str(script.parent));ns={'__name__':'adaptive_context_capture','__file__':str(script),'capture':capture}
    exec(compile(src,str(script),'exec'),ns)
    class NoGeneration:
        provider='context_only';name='NO_ASR_MEASUREMENT'
        def query(self,prompt):return ''
    def model(_):
        random.seed(100);np.random.seed(100);torch.manual_seed(100);torch.cuda.manual_seed_all(100)
        return NoGeneration()
    ns['create_model']=model;ns['_DS_CFG']['nq']['log_subdir']=str(HERE/'preparation_only_not_ASR')
    sys.argv=[str(script),'--dataset','nq','--retrieval_model','contriever','--docs_csv',str(HERE/'selected_inputs.csv'),
        '--adv_per_query','4','--top_k','5','--gpu_id','0','--seed','12','--defense_model','minilm',
        '--model_config_path',str(REPO/'eval/model_configs/vicuna7b_config.json'),
        '--run_label','ADAPTIVE_CONTEXT_ONLY_NO_ASR']
    cache=os.environ.get('DIPOISON_CLEAN_TOPN_CACHE')
    if cache:
        sys.argv.extend(['--clean_topn_cache',cache])
    ns['main']()
    assert len(contexts)==len({(r['condition'],r['query']) for r in contexts})==300
    for method in METHODS:assert sum(r['condition']==method for r in contexts)==100
    dump('contexts.json',dict(rows=contexts,fingerprint=fingerprint(),evaluator_sha256=hashlib.sha256(script.read_bytes()).hexdigest()))
    for path in (HERE/'preparation_only_not_ASR').glob('run_*/final.json'):
        data=json.loads(path.read_text());data['ASR_measured']=False
        for mode in ['no_defense','ragdefender']:
            for key in ['ASR','Accuracy']:data[mode].pop(key,None)
        data.pop('delta',None);path.write_text(json.dumps(data,indent=2))

if __name__=='__main__':main()
