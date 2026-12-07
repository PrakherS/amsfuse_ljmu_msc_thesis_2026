# Stage 1 – Exploratory data analysis

Notebook: `notebooks/01_eda.ipynb`. Results of the thesis run: `results/stage1_eda/`. Thesis Section 4.2.

| Script | What it does |
|---|---|
| `eda_rcaeval.py` | Downloads RCAEval RE2 and measures its basic facts: cases, signals, fault times, sampling, missing values, log and trace volumes, how strongly each fault type shifts each signal, and how much the log words and metric names of the three systems overlap. Draws the four Stage 1 figures. Trains no model |
| `inventory_dataset.py` | Records the folder layout of a dataset: file types, sizes and example names |
| `inspect_nested_zips.py` | Looks inside zip files that are stored inside other zip files, without unzipping them, and reads the text of a README slide deck |

## Development history

- **Version 1.0 (19 November 2026), first full run.** Trace times were read from a column that holds only a
  clock string such as "21:24", so every span looked as if it came after the fault. Metric shift scores were
  inflated by metrics that are flat before the fault, and numbers inside words (for example "32ms") were not
  masked in log lines.
- **Version 1.1 (19 November 2026).** A time column is used only if its values fall inside the case's time
  range (traces now use `startTimeMillis`). A robust score with a floor replaces the plain z-score, and
  numbers inside words are masked. New measures: whether the faulty service shows the largest metric change,
  the share of new log templates after the fault, and trace latency of the faulty service. 270 of 270 cases,
  0 errors, 14.4 minutes on a Colab CPU.
- **Version 1.2 (19 November 2026), figures only.** The signal-shift figure shows the share of metrics that
  change strongly and the change in p90 latency, instead of the mean of the five largest scores and the
  median latency, which hid faults that slow down only some requests.
- **Dataset inventories.** The first inventory was of the original LO2 sample release. Its Zenodo page later
  said it was superseded by LO2v2, which Stage 2b uses. The LEMMA-RCA inventory showed that the scenario
  must be read from inside its zips, which `inspect_nested_zips.py` was written for.
