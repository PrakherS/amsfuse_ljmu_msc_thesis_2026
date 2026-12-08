# AMSFuse: Adaptive Multi-Signal Fusion for Anomaly Detection in Microservice Environments

Code, notebooks and results of the MSc thesis of **Prakher Singhal** (student ID 1229671),
Liverpool John Moores University, December 2026. Supervisor: Dr. Rupak Chakraborty.

## About the study

Microservice systems are watched through three signals: **logs** (text events), **metrics** (numbers
sampled every second) and **traces** (the path of each request through the services). AMSFuse turns each
signal into six tokens of 64 numbers per 30-second window and combines them with **cross-modal attention**,
so that each signal can be informed by the others.

The study compares AMSFuse under controlled conditions with three simpler ways of combining the signals
(concatenation, gated fusion and decision-level fusion). All four share the same encoders, data, splits and
training settings, so that only the fusion step differs. Three single-signal baselines (Isolation Forest,
DeepLog and TraceAnomaly) are also included.

| Research question | Short answer |
|---|---|
| **RQ1** Does attention fusion beat late fusion, with statistical significance? | No. All four fusion methods reach test AUC-PR of about 0.994 to 0.9999 on RCAEval. AMSFuse against concatenation: +0.0006, p = 0.20 |
| **RQ2** How much is lost when a signal is missing, and does modality dropout help? | Losing metrics hurts most. Logs or traces can be missing with little loss. Modality dropout helps all four fusion methods alike |
| **RQ3** Does a model trained on one system work on another with the same signals? | Yes between similar systems (Online Boutique and Train Ticket), no on very different ones (LO2v2, LEMMA-RCA) |

## Repository layout

```
├── literature_review/  search log, screening results and the arXiv export script (thesis Section 2.2)
├── data/            one folder per dataset, each with dataset_link.txt (the data itself is not stored here)
├── src/             the code, one folder per stage, in the order it was developed
│   ├── stage1_eda/
│   ├── stage2_data_prep/
│   ├── stage3_models/
│   └── stage4_experiments/
├── notebooks/       one notebook per stage, run from top to bottom
└── results/         the outputs of the thesis run, one folder per stage
```

Each `src/` folder has a README with what its scripts do and how the code changed during development.

## Datasets

| Dataset | Systems | Signals used | Size | Role | Link |
|---|---|---|---|---|---|
| RCAEval RE2 | Online Boutique, Sock Shop, Train Ticket | logs, metrics, traces (no traces in Sock Shop) | 270 fault cases | main data, RQ1 to RQ3a | [GitHub](https://github.com/phamquiluan/RCAEval), [Zenodo](https://zenodo.org/records/14504481) |
| LO2v2 | Light-OAuth2 (light-oauth2-logs, LO2v2-metrics) | logs, metrics | 115 runs of 54 tests (114 used) | target system for RQ3b | [Zenodo](https://zenodo.org/records/18937117) |
| LEMMA-RCA | Bookinfo (Product Review, scenario 20220606) | logs, metrics | one incident, 49 hours | case study for RQ3b | [website](https://lemma-rca.github.io), [Hugging Face](https://huggingface.co/Lemma-RCA-NEC) |

The notebooks download the data themselves. See `data/*/dataset_link.txt` for details.

## How to run

The notebooks are written for **Google Colab** (01 to 03) and **Kaggle** (04). Run them in this order.
Each notebook clones this repository in its first cell, so no files need to be uploaded by hand. Prepared
data, runs and reports are kept in Google Drive under `MyDrive/AMSFuse/`, so a notebook can be continued
after a disconnect: finished steps are skipped.

| Notebook | Platform and runtime | Time in the saved run | What it does |
|---|---|---|---|
| `01_eda.ipynb` | Colab, CPU | about 22 min | Exploratory analysis of RCAEval RE2, the four Stage 1 figures |
| `02a_prepare_rcaeval.ipynb` | Colab, CPU (T4 optional) | about 50 min + download | Prepare RCAEval: scaling, log templates, trace summaries, windows, splits, leakage checks, deeper EDA |
| `02b_prepare_lo2v2.ipynb` | Colab, CPU | about 52 min + download | Prepare LO2v2 in the same layout |
| `02c_prepare_lemma.ipynb` | Colab, CPU | about 30 min + download | Prepare LEMMA-RCA scenario 20220606 in the same layout |
| `03_models_split0.ipynb` | Colab, T4 GPU | about 42 min | Data check, the four fusion models and three baselines on split 0, controls, pack for Kaggle |
| `04_experiments_kaggle.ipynb` | Kaggle, T4 GPU | about 5.6 h | The final experiments on all five splits and the statistics (kept with the outputs of the thesis run) |

**Before running a notebook in Colab:** open **Edit > Notebook settings** and make sure **"Omit code cell
output when saving this notebook"** is not ticked, so that the outputs are saved with the notebook.

**To keep a run in this repository:** in Colab, **File > Save** (or **File > Save a copy in GitHub**),
then choose this repository, branch `main` and the same path (for example `notebooks/01_eda.ipynb`).

## Software versions

The study was implemented in Python 3.13.18.

| Library | Version | Used for |
|---|---|---|
| PyTorch | 2.14.1 (Google Colab), 2.11.0 (Kaggle) | all neural models |
| Hugging Face Transformers | 5.24.0 | the frozen DistilBERT model (`distilbert-base-uncased`) for log templates |
| Drain3 | 0.9.11 | log template extraction (Drain parser) |
| scikit-learn | 1.6.1 | Isolation Forest baseline and evaluation measures |
| SciPy | 1.16.3 | Wilcoxon and Friedman tests |
| pandas, NumPy, PyArrow | 2.2.3, 2.4.6, 23.0.1 | data handling |

Colab and Kaggle already include most of these. `requirements.txt` installs the rest. The second cell of
every notebook prints the versions in use.

## Results

`results/` holds the outputs of the run behind the thesis. The main tables are in
`results/stage4_experiments/`:

| File | Thesis |
|---|---|
| `rq1_main.csv` | Table 5.1 (test AUC-PR by system and method) |
| `rq1_vs_amsfuse.csv` | Table 5.2 (AMSFuse against each other method, Wilcoxon test) |
| `rq1_friedman.csv` | Table B.3 (Friedman test) |
| `rq2_missing.csv` | Tables 5.3, 5.4 and B.4 (signals removed at test time) |
| `rq3a_transfer.csv` | Table 5.5 (transfer between Online Boutique and Train Ticket) |
| `rq3b_transfer.csv` | Tables 5.6 and 5.7 (LO2v2 and LEMMA-RCA) |
| `placebo.csv` | Table 5.8 (placebo check for time drift) |
| `latency.csv` | Table 5.9 (inference time and size) |
| `all_runs.csv` | every run and evaluation |
| `stage4_results.md` | all tables in one file |
| `kaggle_run.log` | the log of the Kaggle run |

The notebooks 01 to 03 in this repository were run again in December 2026, so their outputs can differ
slightly from the files in `results/`. A new run uses the same data, splits and seed (42), so its results
should be very close to these. Small differences can come from the GPU and from library versions.
