# Stage 4 – Experiments and statistics

Notebook: `notebooks/04_experiments_kaggle.ipynb` (with the outputs of the thesis run). Results:
`results/stage4_experiments/`. Thesis Sections 3.8 and 4.6, and Chapter 5.

| Script | What it does |
|---|---|
| `stats.py` | Reads every finished run and writes the result tables: mean and standard deviation over the five splits, case-level bootstrap intervals, a paired bootstrap and the Wilcoxon signed-rank test (with rank-biserial effect size) for each method against AMSFuse, the Friedman test, the placebo table, and inference time and size |

The experiments themselves use the Stage 3 code (`src/stage3_models/train.py` and `baselines.py`).
Notebook 04 runs on Kaggle with the zip made in the last cell of notebook 03.

## Development history

- **Kaggle route (27 November 2026).** The experiments were moved from Colab to Kaggle to use its free GPU
  hours. The notebook is ordered by importance (Part A first, then Part B), so that the results the thesis
  needs most would finish first if the run stopped early.
- **Final run (27 November 2026).** One background run of about 5.6 hours on a Tesla T4: 171 trained models,
  718 evaluations and 120 few-shot runs. Two evaluations stopped with an undefined value (see
  `src/stage3_models/README.md`), and the code was corrected afterwards.
