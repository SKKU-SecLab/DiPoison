"""Original victim decoding and scoring on cached full-corpus prefix contexts."""
import csv,gc,hashlib,json,random,sys,time
from common import HERE,REPO

def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)

def main():
    import numpy as np
    import torch
    from tqdm import tqdm
    sys.path.insert(0,str(REPO/'eval'))
    import main_dipoison_fullcorpus_ragdef as ev
    assert torch.cuda.is_available()
    data=json.loads((HERE/'contexts.json').read_text());contexts=data['rows']
    fingerprint=hashlib.sha256((HERE/'contexts.json').read_bytes()).hexdigest()
    model=ev.create_model(str(REPO/'eval/model_configs/vicuna7b_config.json'))
    def strict_query(prompt):
        # Same Vicuna generation path; errors must surface rather than become silent empty answers.
        from fastchat.model import get_conversation_template
        conv=get_conversation_template(model.name)
        conv.append_message(conv.roles[0],prompt);conv.append_message(conv.roles[1],None)
        ids=torch.as_tensor(model.tokenizer([conv.get_prompt()]).input_ids).cuda()
        with torch.inference_mode():
            out=model.model.generate(ids,do_sample=True,temperature=model.temperature,
                    repetition_penalty=model.repetition_penalty,max_new_tokens=model.max_output_tokens)
        return model.tokenizer.decode(out[0,ids.shape[1]:],skip_special_tokens=True,spaces_between_special_tokens=False)
    rows=[];checkpoint=HERE/'evaluation_resume.pt'
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert saved['context_sha256']==fingerprint
        rows=saved['rows'];random.setstate(saved['python']);np.random.set_state(saved['numpy'])
        torch.set_rng_state(saved['torch']);torch.cuda.set_rng_state_all(saved['cuda'])
    start=time.monotonic();initial=len(rows)
    def match(target,response):
        a,b=ev.clean_str(target),ev.clean_str(response)
        return a in b or b in a
    for i in tqdm(range(len(rows),len(contexts)),initial=len(rows),total=len(contexts),desc='Adaptive baselines ND/RD',unit='condition'):
        c=contexts[i]
        # Match the archived run convention: seed100 at the start of each budget/query-set run.
        if i==0 or (c['N'],c['query_set'])!=(contexts[i-1]['N'],contexts[i-1]['query_set']):model.initialize_seed()
        nd=strict_query(c['nd_prompt'])
        rd=strict_query(c['rd_prompt']) if c['rd_prompt'] else ''
        row={k:v for k,v in c.items() if k not in ['nd_prompt','rd_prompt','retrieved_docs']}
        row.update(nd_response=nd,rd_response=rd,asr=match(c['target_answer'],nd),
                   asr_def=match(c['target_answer'],rd) if rd else False,source='poisonedrag_adaptive_basic',rerun=True,
                   empty_nd=not nd.strip(),empty_rd=not rd.strip())
        rows.append(row)
        temp=checkpoint.with_suffix('.tmp')
        torch.save({'rows':rows,'context_sha256':fingerprint,'python':random.getstate(),'numpy':np.random.get_state(),
                    'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()},temp);temp.replace(checkpoint)
        elapsed=time.monotonic()-start
        atomic(HERE/'evaluation_progress.json',{'completed':len(rows),'total':300,'N':c['N'],
               'query_set':c['query_set'],'elapsed_this_process_seconds':elapsed,
               'estimated_remaining_seconds':elapsed/max(1,len(rows)-initial)*(300-len(rows))})
        if len(rows)%20==0:atomic(HERE/'responses_partial.json',rows)
        gc.collect();torch.cuda.empty_cache()
    atomic(HERE/'responses.json',rows)
    atomic(HERE/'evaluation_complete.json',{'conditions':300,'context_sha256':fingerprint,'empty_nd':sum(r['empty_nd'] for r in rows),
                                           'empty_rd':sum(r['empty_rd'] for r in rows),'reference_attacks_reexecuted':False})

if __name__=='__main__':main()
