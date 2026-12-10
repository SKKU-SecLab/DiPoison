# DiPoison

Evaluation materials for *Divide and Poison: Dispersed RAG Poisoning Evades Similarity-Based Defenses*.

| Directory | Contents |
|---|---|
| [eval](eval/) | Submission scripts for clean NQ accuracy and GPT-2 XL perplexity on clean, baseline, and ablation documents. |
| [data/eval](data/eval/) | Submission NQ question metadata and relevance assessments. |
| [rebuttal/evaluation](rebuttal/evaluation/) | HotpotQA accuracy scoring and summary statistics for the extended paper. |
| [rebuttal/results](rebuttal/results/) | Aggregate results for seed construction (§3.1), inference variability and cost (§4.1), filtering (§4.2), retriever transfer (§4.3), evidence density and utility (§4.4), and ablations (§4.5). |

The files under `eval/` and `data/eval/` are unchanged from submission commit `7690c38184b2bce83f06c9911c49a67bef838b6e`. The evaluation scripts require separately supplied models, corpus, and experiment inputs.

Run `python3 rebuttal/evaluation/summarize.py` to reproduce the inference-seed statistics, pooled HotpotQA accuracy, and passage survival rates from the archived counts. The additional RAGParadox retriever-transfer results use automatic target matching.
