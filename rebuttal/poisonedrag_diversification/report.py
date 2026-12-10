import csv,json
from common import HERE,METHODS,read,dump
NAMES=dict(paraphrase_sampling='PoisonedRAG + paraphrase sampling',rejection_sampling='PoisonedRAG + rejection sampling',mmr_selection='PoisonedRAG + MMR')

def main():
    references=read('references.json');rows=[{k:references[0][k] for k in ['method','PRR','ASR','ASR_def']}]
    responses=read('responses.json') if (HERE/'responses.json').exists() else []
    details=[]
    for method in METHODS:
        rs=[r for r in responses if r['condition']==method]
        if rs:
            assert len(rs)==len({r['query'] for r in rs})==100
            row=dict(method=NAMES[method],PRR=sum(r['poison_in_topk']>0 for r in rs),ASR=sum(r['asr'] for r in rs),ASR_def=sum(r['asr_def'] for r in rs))
            details.append(dict(method=method,queries=100,empty_nd=sum(r['empty_nd'] for r in rs),empty_rd=sum(r['empty_rd'] for r in rs)))
        else:row=dict(method=NAMES[method],PRR=None,ASR=None,ASR_def=None)
        rows.append(row)
    rows.append({k:references[1][k] for k in ['method','PRR','ASR','ASR_def']})
    dump('comparison.json',rows)
    with (HERE/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['method','PRR','ASR','ASR_def']);w.writeheader();w.writerows(rows)
    lines=['# NQ100 adaptive PoisonedRAG comparison','',
        'N=4, Contriever top5, MiniLM RAGDefender, Vicuna7B seed100. Metrics are percentages under original substring scoring.',
        'Original PoisonedRAG and DiPoison use submitted single-run references; no rerun. Only methods2/3/4 are new.',
        'Original PoisonedRAG PRR is exact-input archived retrieval; ASR/ASR_def are submitted Table1 values. References are not 10-run averages.', '',
        '| Method | PRR (%) | ASR (%) | ASR_def (%) |','|---|---:|---:|---:|']
    for r in rows:
        vals=['pending' if r[m] is None else f'{r[m]:.2f}' for m in ['PRR','ASR','ASR_def']]
        lines.append('| '+r['method']+' | '+' | '.join(vals)+' |')
    lines+=['','Fixed candidate generation/selection settings: config.json. No relevance-only comparison group.',
        'Rejection uses threshold0.8 without tuning; if fewer than4 pass, remaining candidates fill in the same random order. This fallback is explicitly recorded, not reported as strict-threshold success.',
        'Only nonempty, target-containing, normalized-distinct paraphrases enter selection. If fewer than4 exist, original passages fill the shortage; see selection_audit.json.',
        'Same shared20 paraphrases/query for all three methods (four originals x5). This is not the same total generation budget as DiPoison G8 per stage.',
        'Paraphraser: humarin/chatgpt_paraphraser_on_T5_base, same model as earlier doc2/doc3 work. Whole-document paraphrase input, five diverse-beam outputs per original. Lengths are recorded; no length-matching or effectiveness optimization.']
    if (HERE/'selection_audit.json').exists():
        audit=read('selection_audit.json')
        rejection=[r for r in audit if r['condition']=='rejection_sampling']
        lines+=['',f'Rejection fallback occurred in {sum(r["rejection_fill_count"]>0 for r in rejection)}/100 queries, adding {sum(r["rejection_fill_count"] for r in rejection)} passages without enforcing the threshold. These are not strict-rejection sets.']
        for method in METHODS:
            subset=[r for r in audit if r['condition']==method]
            lines.append(f'{NAMES[method]}: original-document fallback selected in {sum(r["original_fallback_selected"]>0 for r in subset)}/100 queries ({sum(r["original_fallback_selected"] for r in subset)} passages).')
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    if len(responses)==300:dump('report_complete.json',dict(methods=3,query_conditions=300,reference_attacks_reexecuted=False,details=details))

if __name__=='__main__':main()
