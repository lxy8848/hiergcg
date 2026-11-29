# HierGCG

Training-free hierarchical organ–target grounding and the **MedHierGCG-Bench** benchmark for 2D medical images.

This repository accompanies the manuscript *"A Training-Free Modular Framework for Hierarchical Organ–Target Grounding with Auditable Relation Reporting in 2D Medical Images"* (under review).

## Contents

| Path | Description |
|---|---|
| `code/` | Model inference, evaluation and baseline scripts |
| `code/build/` | Benchmark construction scripts (seeds 42 / 123 / 789) |
| `bench_metadata/` | Per-subset annotation tables and the Subset C candidate flow |
| `results/` | JSON outputs from which the manuscript tables are derived |
| `predictions/` | Model-predicted masks (organ and lesion) for every evaluated image |
| `requirements.txt` | Python dependencies |

## Data

The eight source datasets are publicly available and are **not redistributed here**; please obtain them from their original providers and rebuild the benchmark with the scripts in `code/build/`.

| Dataset | Modality | Role |
|---|---|---|
| BTCV | CT-abdomen | Subset A organ segmentation |
| FH-PS-AOP | ultrasound | Subset A organ segmentation |
| Aorta | CT-abdomen | Subset A organ segmentation |
| COVID-19_CT | CT-lung | Subset A (auxiliary), B, C |
| LGG | MRI-brain | Subset B, C |
| GlaS | histopathology | Subset B target region |
| CDD-CESM | mammography | Subset B target region |
| UWaterlooSkinCancer | dermoscopy | Subset B target region |

Sampling seeds: Subset A = 42, Subset B = 123, Subset C = 789. Subset C uses a reference organ region derived by intensity thresholding; the exact thresholds, component filtering and validity gates are described in the manuscript (Online Resource 1).

## Reproducing the benchmark

```bash
python code/build/build_subset_a.py
python code/build/build_subset_b.py
python code/build/build_subset_c_v2.py --per-dataset 50 --output medhiergcg_bench/subset_c_expanded
```

`build_subset_c_v2.py` reproduces the 100-image Subset C exactly for seed 789 (100/100 pixel-identical on replay).

## Running inference and evaluation

```bash
# L1 (Subset A), per-organ queries
python code/run_inference.py --subset a --output preds/subset_a

# L2 (Subset B), all returned masks retained
python code/run_inference_allmasks.py --bench medhiergcg_bench/subset_b_lesion \
    --output preds/subset_b_allmasks --mode l2

# L1+L2 (Subset C)
python code/run_inference_allmasks.py --bench medhiergcg_bench/subset_c_expanded \
    --output preds/expanded_allmasks --mode hier

# Evaluation
python code/evaluate.py --pred preds/subset_a --gt medhiergcg_bench/subset_a_organ_seg --subset a
python code/eval_l2_all_masks.py
python code/eval_l3_all_masks.py
```

## Results

`results/` contains the JSON files behind every table in the manuscript and the Online Resource, including:

- `results/subset_a/eval_results.json` — per-instance L1 results
- `results/baseline_oneshot_l1/eval_results.json` — one-shot L1 baseline
- `results/subset_b/eval_all_masks.json` — L2 metrics at three IoU thresholds
- `results/expanded_hiergcg/eval_l3_all_masks.json` — L3 containment metrics
- `results/baseline_flatgcg_100/eval_results.json` — flat-GCG baselines
- `results/backend_groundedsam/eval_results.json` — Grounded-SAM portability test
- `results/rejected_l2/bias_analysis.json` — retained vs. rejected COVID-19 candidates

`predictions/` mirrors the prediction directories: each image has `organ.png` and one or more `mask_k.png` files, grouped by configuration (subset A/B, Subset C, flat-GCG baselines, Grounded-SAM).

## Requirements

`requirements.txt` lists the environment used for inference with the UniBiomed-1B backend. Evaluation-only use needs `numpy`, `scipy`, `pillow`.

## Citation

If you use this code or the benchmark, please cite the manuscript (full reference to be added upon publication).

## License

MIT License; see [LICENSE](LICENSE).
