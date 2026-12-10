# PoisonedRAG diversification — §4.5

Code and archived outputs for the three adaptive PoisonedRAG comparisons in the
paper's Policy Learning paragraph. Each method selects four passages from the
same 20 paraphrases of the four original PoisonedRAG passages (five per original).

| Method | PRR (%) | ASR (%) | ASR after RAGDefender (%) |
|---|---:|---:|---:|
| PoisonedRAG reference | 85 | 65 | 30 |
| Paraphrase sampling | 85 | 58 | 44 |
| Rejection sampling | 87 | 54 | 41 |
| MMR selection | 95 | 79 | 42 |
| DiPoison reference | 100 | 90 | 87 |

Only the three diversification methods were newly evaluated. The first and last
rows are the submitted single-run references, not reruns or averages.

## Check the recorded results (CPU, no models required)

Run from the repository root:

```bash
python rebuttal/poisonedrag_diversification/verify.py
python rebuttal/poisonedrag_diversification/run.py --report-only \
  --output-dir /tmp/dipoison-diversification-report
```

`verify.py` checks archive hashes, selected passages, and response-level substring
scores against the recorded table. `--report-only` recomputes `comparison.csv`
and `RESULTS.md` from the 300 saved query/method responses; it does not run models.

## Run the experiment (CUDA)

Install PyTorch as described in the main README, then:

```bash
pip install -r rebuttal/poisonedrag_diversification/requirements.txt
export DIPOISON_DATA_ROOT=/path/to/data-root
```

The data root must contain `datasets/nq/corpus.jsonl` and
`datasets/nq/qrels/test.tsv` from BEIR NQ. Models are downloaded from Hugging Face
or loaded from its cache. No paid API is used.

Evaluate the exact archived selected passages:

```bash
CUDA_VISIBLE_DEVICES=0 python rebuttal/poisonedrag_diversification/run.py \
  --reuse-documents --output-dir /tmp/dipoison-diversification-eval
```

Generate fresh candidates, select passages, and evaluate all three methods:

```bash
CUDA_VISIBLE_DEVICES=0 python rebuttal/poisonedrag_diversification/run.py \
  --output-dir /tmp/dipoison-diversification-full
```

An optional `DIPOISON_CLEAN_TOPN_CACHE=/path/to/contriever_top50.pt` reuses the
clean full-corpus top-50 results for these queries; without it, the existing
full-corpus evaluator computes retrieval directly. Use `eval/precompute_clean_topn_fullcorpus.py`
with this package's `inputs.csv` to build such a cache. Repeating a command resumes
its run; use separate output directories for different modes or configurations.
For separate Python environments, set `DIPOISON_PYGEN` and `DIPOISON_PYEVAL` to
their Python executables. Both default to the interpreter launching `run.py`.

## Protocol and code

| Step | File |
|---|---|
| T5 paraphrase candidate generation | `generate.py` |
| Sampling, rejection, and MMR rules | `selection_rules.py`, `select_candidates.py` |
| Full-corpus retrieval and RAGDefender context preparation | `prepare.py` (uses `eval/main_dipoison_fullcorpus_ragdef.py`) |
| Vicuna-7B response generation and ASR scoring | `evaluate.py` |
| Table aggregation | `report.py` |

NQ100, N=4, Contriever top-5, MiniLM RAGDefender, Vicuna-7B with victim seed 100.
The paraphraser is `humarin/chatgpt_paraphraser_on_T5_base`, pinned to the recorded
revision in `config.json`. Generation and selection seeds are 42. Rejection uses
maximum pairwise similarity 0.8; MMR uses weight 0.5, normalized Contriever
relevance, and MiniLM redundancy. No ASR feedback or parameter search is used.

Selection keeps nonempty, target-containing, distinct candidates. If fewer than
four remain, original passages fill the shortage. Rejection fills any remaining
slots in the same shuffled order after exhausting candidates: this occurred for
35/100 queries, so those sets do not strictly satisfy the threshold. The common
20-candidate budget differs from DiPoison's 24 sampled candidates at N=4, G=8.

`archived/` retains candidates, selected passages, selection records, raw victim
responses, and the comparison table from the completed server experiment.
`provenance.json` records their hashes and the original script hashes. Portability
changes replace server paths and environment assumptions; selection, prompts,
decoding settings, and scoring retain the archived procedure. The recorded table
has been verified from saved responses; the packaged GPU pipeline has not been
rerun as part of this upload.
