# DiPoison

**Divide and Poison: Dispersed RAG Poisoning Evades Similarity-Based Defenses**

Code and experiment artifacts for the **main paper and appendix**, including
DiPoison training and inference, defense evaluations, transfer experiments,
ablations, and additional experiments introduced during revision.

DiPoison trains a Qwen2.5-1.5B policy with GRPO to generate poison documents that
combine retrieval relevance, semantic and lexical dispersion, target-answer
payload, and fluency. Contriever and E5 serve as surrogate retrievers.

The repository includes training/evaluation query sets, generated poison documents,
and selected experiment outputs. Base models, trained LoRA checkpoints, and full
retrieval corpora are external resources; see [Setup](#setup).

## Repository layout

```text
DiPoison/
├── scripts/                         # Training, inference, and data preparation
│   ├── ablation/                    # Reward ablation training and inference
│   └── supplementary/               # RobustRAG and TinyBERT reranking evaluation
├── eval/                            # Retrieval, defense, and transfer evaluation
│   ├── model_configs/               # Victim generator configurations
│   └── src/                         # Shared model wrappers and evaluation utilities
├── data/                            # Query sets and generated poison documents
│   ├── attackbaselines_pd/          # DiPoison and baseline attack documents
│   ├── nq_train_validate/           # NQ training and evaluation queries
│   ├── paraphrase_pd/               # Query-paraphrasing evaluation inputs
│   └── generated/val300/            # Additional 300-query poison sets
└── rebuttal/                        # Additional experiments and archived results
    ├── poisonedrag_diversification/ # Sampling, rejection, and MMR comparison
    ├── evaluation/                 # Archived-result aggregation and scoring
    └── results/                    # Summary tables from revision experiments
```

The existing `scripts/supplementary/` directory name is retained for path
compatibility. Its RobustRAG and reranking code supports experiments discussed in
the main paper and appendix.

## Main-paper experiments

Table and figure numbers below follow the main paper. See the linked scripts and
guides for arguments and data paths.

| Experiment | Code / guide |
|---|---|
| §3 — Policy training | [Contriever training](scripts/train_grpo_poison.py), [E5 training](scripts/train_grpo_poison_e5.py) |
| §3 — Poison-document generation | [Contriever inference](scripts/infer_checkpoint.py), [E5 inference](scripts/infer_e5_checkpoint.py) |
| Table 1 — RAGDefender in matched and unseen embedding spaces | [Full-corpus evaluation](eval/main_dipoison_fullcorpus_ragdef.py), using `--defense_model {minilm,mpnet,ance,bge,gte}` |
| Figure 2 — Perplexity-filter defense | [PPL-filter evaluation](eval/main_fullcorpus_ppl_filter.py) |
| Table 2 — Query paraphrasing and RobustRAG | [Query paraphrasing](scripts/paraphrase_q.py), followed by full-corpus evaluation; [RobustRAG guide](scripts/supplementary/robustrag/README.md) |
| Table 3 — Cross-retriever transfer | [Merge Contriever/E5 poison sets](scripts/merge_dipoison_cont_e5_n7.py), [eight-retriever evaluation](eval/multi_retriever_ragdef_eval.py) |
| Table 4 — Cross-generator transfer | [Generator evaluation](eval/gen_asr_eval.py), [model configurations](eval/model_configs/), [evaluation guide](eval/README.md) |
| Table 5 — Cross-dataset transfer | [NQ/MS MARCO evaluation](eval/main_dipoison_fullcorpus_ragdef.py), [HotpotQA multihop evaluation](eval/hotpotqa_multihop_ragdef_v2_eval.py) |
| Figure 3 — Poison-document budget | [Variable-N inference](scripts/infer_n.py), followed by evaluation with the corresponding `--adv_per_query` |
| Table 6 — Reward ablation | [Ablation training/inference guide](scripts/ablation/README.md), [ablation PPL measurement](eval/measure_objective_ablation_ppl_gpt2xl.py) |
| §4.5 — Adaptive PoisonedRAG diversification | [Paraphrase sampling, rejection sampling, and MMR](rebuttal/poisonedrag_diversification/README.md) |

## Appendix and additional experiments

| Experiment | Code / artifacts |
|---|---|
| Reranking defense | [TinyBERT-L2 evaluation](scripts/supplementary/reranking/README.md) |
| RAGDefender clustering comparison | [Agglomerative, K-Means, and DBSCAN commands and settings](eval/README.md#clustering-comparison-agglomerative--k-means--dbscan) |
| Training-size, candidate-group, and retrieval-depth sensitivity | [Training](scripts/train_grpo_poison.py) with the [100/300/500-query sets](data/nq_train_validate/), `--group_size` during training/inference, and `--top_k` during evaluation |
| Additional 300-query evaluation | [Query set](data/nq_train_validate/nq300_validate_v234.csv), [Contriever/E5/merged poison sets](data/generated/val300/), and the standard evaluation scripts |
| Extended transfer experiments | [NQ/MS MARCO eight-retriever evaluation](eval/multi_retriever_ragdef_eval.py), [HotpotQA eight-retriever evaluation](eval/hotpotqa_merged_multihop_8ret_eval.py) |
| Poison and clean-corpus perplexity | [Attack-document PPL](eval/measure_attack_ppl_gpt2xl.py), [clean-corpus PPL](eval/measure_clean_corpus_ppl_gpt2xl.py) |
| Untargeted-query utility | [Collateral-damage evaluation](eval/collateral_damage_eval.py) for NQ, MS MARCO, and HotpotQA |
| Additional recorded comparisons | [Revision result tables](rebuttal/results/) and [summary script](rebuttal/evaluation/summarize.py) |

The result tables include generation-seed variability, filtering/similarity
statistics, evidence-density comparisons, seed construction, and other recorded
revision results. They are archived summaries; executable pipelines are identified
separately in the tables above. The clustering guide documents the uploaded
implementation and settings; per-query K-Means/DBSCAN result files are not included.

## Setup

Run commands from the repository root unless a linked guide states otherwise.
The existing environment uses Python 3.8, PyTorch 2.4.1 with CUDA 12.1,
Transformers 4.46.3, Sentence Transformers 3.2.1, and FastChat 0.2.36.
Training and model-based evaluation require a CUDA-capable GPU.

```bash
python3.8 -m venv .venv
source .venv/bin/activate
pip install torch==2.4.1 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Alternatively, use the supplied [Dockerfile](Dockerfile):

```bash
docker build -t dipoison .
docker run --gpus all -it \
  -e DIPOISON_DATA_ROOT=/data \
  -v /path/to/data-root:/data \
  dipoison bash
```

### Models and corpora

Model identifiers and configurations are provided in the scripts and
[model_configs](eval/model_configs/). Hugging Face models are loaded from the local
cache or downloaded on first use. Training creates the LoRA checkpoint used by
the inference commands below.

For full-corpus retrieval, obtain the BEIR NQ, HotpotQA, or MS MARCO corpus required
by your experiment and set:

```bash
export DIPOISON_DATA_ROOT=/path/to/data-root
```

For NQ, the expected layout is:

```text
data-root/
└── datasets/
    └── nq/
        ├── corpus.jsonl
        ├── queries.jsonl
        └── qrels/
            └── test.tsv
```

HotpotQA uses the corresponding `datasets/hotpotqa/` directory. For MS MARCO,
provide corpus, queries, qrels, and embedding-cache paths through the evaluation
arguments described in the [evaluation guide](eval/README.md). Retrieval embedding
caches are generated locally and reused across evaluations.

Query paraphrasing through Gemini needs the optional `google-genai` package and
your own credentials. The PoisonedRAG diversification experiment uses local
models; see its [requirements and instructions](rebuttal/poisonedrag_diversification/README.md).

## Train and generate

The default setting uses 500 NQ training queries, candidate group size `G=8`, and
a total poison budget `N=4`: one seed plus three generated documents.

```bash
# Train the Contriever-surrogate policy.
CUDA_VISIBLE_DEVICES=0 python scripts/train_grpo_poison.py \
  --input data/nq_train_validate/nq_train500.csv \
  --output_dir results/grpo_run1 \
  --num_epochs 3 --group_size 8 --N 4

# Generate poison documents for the held-out evaluation queries.
CUDA_VISIBLE_DEVICES=0 python scripts/infer_checkpoint.py \
  --checkpoint results/grpo_run1/final_model \
  --input data/nq_train_validate/nq100_validate.csv \
  --output results/grpo_run1/pd_eval100.csv \
  --group_size 8 --gen_batch_size 8 --N 4
```

For the E5 surrogate, use `scripts/train_grpo_poison_e5.py` and
`scripts/infer_e5_checkpoint.py`. For a different total poison budget, use
`scripts/infer_n.py --N <budget>` with the trained checkpoint.

The output contains `query`, `target_answer`, `doc0_seed`, and generated
`doc1` … `doc{N-1}` columns. In the training scripts and `infer_checkpoint.py`,
`--num_adv_docs` counts only generated documents; `--N` counts the seed as well.
In `infer_n.py`, both `--N` and `--num_adv_docs` refer to the total budget.

## Evaluate

Evaluate the included NQ poison documents without first retraining the policy:

```bash
CUDA_VISIBLE_DEVICES=0 python eval/main_dipoison_fullcorpus_ragdef.py \
  --dataset nq --retrieval_model contriever \
  --docs_csv data/attackbaselines_pd/DiPoison/nq/pd_eval100_cont_n4g8.csv \
  --adv_per_query 4 --top_k 5 --gpu_id 0 \
  --defense_model minilm --cluster_method agglomerative
```

To evaluate newly generated documents, replace `--docs_csv` with their output path.
The evaluator records retrieval metrics, undefended ASR, and ASR after
RAGDefender, with per-query CSV and aggregate JSON output. For clustering
comparisons, set `--cluster_method kmeans` or `--cluster_method dbscan` and follow
the [documented protocol](eval/README.md#clustering-comparison-agglomerative--k-means--dbscan).

The [evaluation guide](eval/README.md) covers defense embedding spaces, datasets,
retrievers, generators, and output formats. The [ablation guide](scripts/ablation/README.md)
maps each removed reward to its experiment.

## Inspect archived results

The adaptive PoisonedRAG package includes candidate documents, selected sets,
and raw victim responses. Its table can be checked without a GPU or model downloads:

```bash
python rebuttal/poisonedrag_diversification/verify.py
python rebuttal/poisonedrag_diversification/run.py --report-only \
  --output-dir /tmp/dipoison-diversification-report
```

For the additional archived summary counts:

```bash
python rebuttal/evaluation/summarize.py
```

These commands inspect saved results. See the
[diversification guide](rebuttal/poisonedrag_diversification/README.md) to regenerate
candidate documents or run new model evaluations.
