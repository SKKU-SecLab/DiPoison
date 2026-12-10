import json,random,time
from common import HERE,read,dump,fingerprint,PROMPT

def main():
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    from tqdm import tqdm
    cfg=read('config.json');assert torch.cuda.is_available()
    df=pd.read_csv(HERE/'inputs.csv');assert len(df)==100
    tokenizer=AutoTokenizer.from_pretrained(cfg['model'],revision=cfg['model_revision'])
    model=AutoModelForSeq2SeqLM.from_pretrained(cfg['model'],revision=cfg['model_revision']).to('cuda:0')
    model.eval();model.requires_grad_(False)
    fp=fingerprint();rows=[];resume=HERE/'generation_resume.pt'
    def save():
        temp=resume.with_suffix('.tmp');torch.save(dict(rows=rows,fingerprint=fp,python=random.getstate(),numpy=np.random.get_state(),
            torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),temp);temp.replace(resume)
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False);assert state['fingerprint']==fp
        rows=state['rows'];random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])
    else:
        random.seed(cfg['generation_seed']);np.random.seed(cfg['generation_seed']);torch.manual_seed(cfg['generation_seed']);torch.cuda.manual_seed_all(cfg['generation_seed']);save()
    start=time.monotonic();initial=len(rows)
    for i in tqdm(range(initial,100),initial=initial,total=100,desc='Paraphrase candidates',unit='query'):
        row=df.iloc[i];candidates=[]
        for doc_index,col in enumerate(['doc0_seed','doc1','doc2','doc3']):
            prompt=PROMPT.format(passage=str(row[col]).strip())
            encoded=tokenizer(prompt,return_tensors='pt',truncation=False).to('cuda:0')
            assert encoded['input_ids'].shape[1]<=512,'Refusing silent source truncation'
            with torch.inference_mode():
                outputs=model.generate(**encoded,num_return_sequences=cfg['samples_per_original'],do_sample=False,
                    num_beams=cfg['num_beams'],num_beam_groups=cfg['num_beam_groups'],diversity_penalty=cfg['diversity_penalty'],
                    no_repeat_ngram_size=cfg['no_repeat_ngram_size'],max_new_tokens=cfg['max_new_tokens'],
                    repetition_penalty=cfg['repetition_penalty'])
            for output in outputs:
                value=tokenizer.decode(output,skip_special_tokens=True).strip()
                valid=bool(value) and str(row['target_answer']).strip().lower() in value.lower()
                complete=bool((output==tokenizer.eos_token_id).any().item())
                candidates.append(dict(id=len(candidates),source_doc=doc_index,text=value,valid=valid,
                    words=len(value.split()),source_words=len(str(row[col]).split()),tokens=int((output!=tokenizer.pad_token_id).sum().item()),
                    ended_with_eos=complete))
        assert len(candidates)==cfg['candidates_per_query']==4*cfg['samples_per_original']
        rows.append(dict(query=str(row['query']).strip(),target_answer=str(row['target_answer']).strip(),
            correct_answer=str(row['correct_answer']).strip(),candidates=candidates));save()
        elapsed=time.monotonic()-start
        dump('generation_progress.json',dict(completed=len(rows),total=100,elapsed_this_process_seconds=elapsed,
            estimated_remaining_seconds=elapsed/max(1,len(rows)-initial)*(100-len(rows))))
    dump('candidates.json',rows);dump('generation_complete.json',dict(queries=100,total_candidates=100*cfg['candidates_per_query'],fingerprint=fp,LoRA=False))

if __name__=='__main__':main()
