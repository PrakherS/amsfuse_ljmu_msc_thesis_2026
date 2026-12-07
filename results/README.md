# Results of the thesis run

These are the outputs of the run behind the thesis, one folder per stage. They are kept so that the numbers
in the thesis can be checked without running the notebooks again.

| Folder | Produced by | Contents |
|---|---|---|
| `stage1_eda/` | `notebooks/01_eda.ipynb` | EDA tables of RCAEval RE2 and the four Stage 1 figures in `figures/` |
| `stage2_data_prep/rcaeval/` | `notebooks/02a_prepare_rcaeval.ipynb` | Preparation report, leakage checks, deeper EDA tables, the four Stage 2 figures in `figures/`, most common log templates |
| `stage2_data_prep/lo2v2/` | `notebooks/02b_prepare_lo2v2.ipynb` | Run and test inventory, preparation report, leakage checks, log templates |
| `stage2_data_prep/lemma/` | `notebooks/02c_prepare_lemma.ipynb` | Preparation report, timeline, metric and trace change, log templates |
| `stage2_data_prep/data_dictionary.md` | | What the prepared data holds, file by file and column by column |
| `stage3_models/` | `notebooks/03_models_split0.ipynb` | Data check, split 0 results of every run, scores by fault type, LO2v2 diagnosis |
| `stage4_experiments/` | `notebooks/04_experiments_kaggle.ipynb` | The result tables of Chapter 5 and Appendix B, and the Kaggle run log |

In `stage3_models/runs/`, run folders without `_bal` in their name come from the first code version (1.0,
before the balanced loss) and are kept for the record. The thesis uses the `_bal` runs, made with version
1.3. The version of every run is in its `config.json`.

The prepared data and the trained models are not stored here because of their size. The notebooks make
them again.
