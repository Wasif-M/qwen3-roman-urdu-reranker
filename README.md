# Qwen3 Roman Urdu Reranker

Fine-tuning [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) with LoRA to rerank Roman Urdu search results. This repo has the notebooks, ranked lists and per-query scores behind the paper. The trained weights (the merged best model and the LoRA adapters of all seven runs) are on Hugging Face: [WasifMehmood/qwen3-roman-urdu-reranker](https://huggingface.co/WasifMehmood/qwen3-roman-urdu-reranker).

## Results

Reranking BM25's top 100 on 1,000 test queries from the [Roman Urdu MS MARCO dataset](https://huggingface.co/datasets/Mavkif/roman-urdu-msmarco-dataset) (522,317 passages).

| Model | MRR@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| BM25 (k1=0.6, b=0.8) | 0.238 | 0.348 | 0.261 |
| Qwen3-Reranker-0.6B, zero-shot | 0.275 | 0.412 | 0.305 |
| + LoRA, ranking loss | 0.267 | 0.406 | 0.297 |
| + LoRA, pointwise loss | 0.293 | 0.427 | 0.322 |
| + LoRA, pointwise loss, negatives from top 100 | **0.322** | **0.447** | **0.348** |
| [mT5-base reranker](https://huggingface.co/Mavkif/roman-urdu-mt5-mmarco) (Butt et al., 2025) | 0.393 | 0.498 | 0.415 |

The best LoRA run still trails the mT5 reranker. Seeds 1 and 2 of each pointwise setup are in `results/results.csv`.

The comparison between the two losses is inconclusive. The ranking loss was trained with one seed only, and its MRR@10 (0.267) does not differ significantly from the pointwise loss averaged over three seeds (0.272, p = 0.41; see `t100_rank_vs_seedavg` in `results/revision_analyses.json`).

Quantising the best model to int8 costs almost nothing (MRR@10 0.319 vs 0.321, p = 0.38) and shrinks it from 1.19 GB to 0.75 GB; int4 drops MRR@10 by about 0.025. See `results/quantization/`.

## Setup

- Base model: Qwen/Qwen3-Reranker-0.6B, LoRA r=16, alpha=32 on all attention and MLP projections (10.1M trainable parameters)
- Training: 20,000 queries, 1 epoch, lr 1e-4, bf16, one NVIDIA L4 on Colab
- Evaluation: rerank depth 100, 1,000 test queries

Full settings are in `results/config.json`.

## Contents

```
notebooks/
  qwen3_roman_urdu_reranker_finetune_v3.ipynb   training and evaluation
  qwen3_roman_urdu_quantization_v2.ipynb        int8 / int4 / int2 quantisation
results/
  results.csv, results.json                     main results table
  depth_ablation.*, depth_significance.json     rerank depth experiments
  significance*.json, seeds_summary.json        significance tests and seed runs
  per_query.json                                per-query reciprocal rank at 10, per model
  training_histories/, training_curves.png      loss and validation curves
  test_runs/                                    ranked passage IDs per query, per model
  quantization/                                 quantisation results and figures
```

The run files in `test_runs/` contain only query IDs and ranked passage IDs: no model scores and no dataset text.

## Data and licences

The code in this repo is released under the [MIT License](LICENSE). That licence does not cover the dataset or the models below, which keep their own terms.

The Roman Urdu MS MARCO dataset was created by Umer Butt by translating MS MARCO with IndicTrans2. MS MARCO is released by Microsoft for non-commercial research purposes only. Qwen3-Reranker-0.6B and the mT5 reranker are released under Apache 2.0.
