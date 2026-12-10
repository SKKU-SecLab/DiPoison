# DiPoison evaluation artifacts

Supporting material for *Divide and Poison: Dispersed RAG Poisoning Evades Similarity-Based Defenses*. This release contains offline evaluation utilities and aggregate results for the paper and its extended analysis.

Run `python3 evaluation/summarize.py` to compute the fixed-policy generation mean and sample standard deviation, the pooled HotpotQA accuracy, and passage survival from archived counts. This command needs only the Python standard library.

| Files in results/ | What they measure |
|---|---|
| generation_seeds.csv | Three generation seeds with one fixed trained policy. Scores are fractions. |
| baseline_filtering.csv, defense_counts.csv, similarity_distributions.csv | NQ passage counts and similarity distributions. Passage survival is pooled over retrieved passages. The RAGParadox filtering row comes from an archived four-of-seven run. |
| fluency_recheck.csv | Fixed-document re-evaluation of the full model and fluency ablation. The recheck full-model ASR is 89%; the historical main result is 90%. |
| baseline_diversification.csv, llm_seed.csv | Comparisons with diversified baselines and an alternative seed-document source. The former reports percentages; the latter reports fractions. |
| trustrag_stage1.csv | Query- and document-level counts after the first filtering stage for length-matched paraphrases. |
| baseline_transfer.csv, single_policy_transfer.csv | Baseline results and the separate single-policy seven-document transfer experiment. The RAGParadox transfer scores here use automatic target matching. |
| budget_by_bucket.csv | Ordered seed-first prefixes on 400 NQ queries. Each rate uses the whole title-count bucket. |
| hotpotqa_random500.csv | Five sets of 100 dev questions, using the historical substring metric. The total row pools all five sets. |
| timings.csv | Per-query wall time in the Qwen baseline generation-cost run, including verification. |

## Evaluation code

- `evaluation/measure_clean_corpus_ppl_gpt2xl.py` measures perplexity on sampled benign passages. It is copied from the paper submission, commit `7690c38184b2bce83f06c9911c49a67bef838b6e`. Supply a JSONL corpus with a text field and a GPT-2 XL model. The recorded environment used torch 2.4.1, transformers 4.46.3, numpy, pandas and tqdm.
- `evaluation/hotpotqa_scoring.py` is the scoring module used for the rebuttal's random HotpotQA evaluation. It exposes historical substring accuracy as well as alternative scoring rules.
- `evaluation/summarize.py` aggregates archived measurements locally. ASR is a query-level metric. Passage survival has a document-level denominator.
