# DiPoison evaluation artifacts

Evaluation code and aggregate measurements accompanying *Divide and Poison: Dispersed RAG Poisoning Evades Similarity-Based Defenses*.

Run `python3 evaluation/summarize.py` to recompute generation-seed statistics, pooled HotpotQA accuracy, and passage survival using the Python standard library.

| Paper section | Files in results/ | Coverage |
|---|---|---|
| §3.1 Seed construction | llm_seed.csv | Submitted seed and alternative LLM seed on NQ. Rates are fractions. |
| §4.1 Evaluation | generation_seeds.csv | Three inference seeds on the same trained checkpoint. ASR columns are fractions. |
| §4.1 Cost | baseline_cost.csv | Mean wall time per query for the four-document Qwen baseline, including verification. |
| §4.2 Filtering | baseline_filtering.csv, trustrag_stage1.csv | NQ passage survival under RAGDefender and set-level survival after TrustRAG Stage 1. The RAGParadox filtering row uses the archived four-of-seven run. |
| §4.3 Retriever transfer | baseline_transfer.csv | Top-10 defended ASR on NQ for eight retrievers at budget seven. The merged DiPoison row for each retriever comes from supplementary Table 10(a). The additional RAGParadox comparison uses automatic target matching. |
| §4.4 Evidence density and utility | budget_by_bucket.csv, hotpotqa_random500.csv | Fixed seed-first prefixes by same-title passage count and historical substring accuracy on five sets of 100 HotpotQA dev questions. |
| §4.5 Reward ablation | fluency_recheck.csv, defense_counts.csv, similarity_distributions.csv | Corrected fluency-ablation result, removal counts, and median similarity of retrieved poison pairs with and without lexical dispersion. TF-IDF uses a shared vocabulary. |
| §4.5 Baseline diversification | baseline_diversification.csv | NQ baseline comparison. Rates are percentages. |

## Evaluation code

- `evaluation/measure_clean_corpus_ppl_gpt2xl.py` measures perplexity on sampled benign passages (§4.2). Source: paper submission commit `7690c38184b2bce83f06c9911c49a67bef838b6e`. Supply a JSONL corpus containing a text field and a GPT-2 XL model. The recorded environment used torch 2.4.1, transformers 4.46.3, numpy, pandas and tqdm.
- `evaluation/hotpotqa_scoring.py` implements the historical substring score used for the HotpotQA results in §4.4.
- `evaluation/summarize.py` aggregates archived counts. Generation variability is reported as the sample standard deviation in percentage points.
