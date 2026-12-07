# Stage 2 – Data preparation

Notebooks: `notebooks/02a_prepare_rcaeval.ipynb`, `02b_prepare_lo2v2.ipynb` and `02c_prepare_lemma.ipynb`.
Results of the thesis run: `results/stage2_data_prep/` (with `data_dictionary.md`, which describes every
prepared file and column). Thesis Sections 3.4 and 4.3.

| Script | What it does |
|---|---|
| `rcaeval_io.py` | Reads the raw RCAEval files of one case: metrics, logs and traces |
| `prep_rcaeval.py` | Prepares RCAEval in three steps: `cases` (per case: metrics on a 1-second grid with a mask and robust scaling, log lines cleaned and grouped by Drain, per-service trace summaries and call edges), `finalise` (common layout, log templates, 10/30/60-second windows with labels, five splits by case) and `report` (checks and leakage tests) |
| `eda_deep.py` | Deeper EDA on the prepared data and the four Stage 2 figures |
| `embed_templates.py` | Turns each log template into a vector with the frozen DistilBERT model (`distilbert-base-uncased`) |
| `inspect_lo2v2.py` | Looks inside the LO2v2 zips over the internet without downloading the data |
| `prep_lo2v2.py` | Gives LO2v2 the same layout as RCAEval (`runs`, `finalise`, `report`) |
| `inspect_lemma.py` | Looks inside the files of LEMMA-RCA scenario 20220606 |
| `prep_lemma.py` | Reads the Bookinfo logs, traces and metrics of LEMMA-RCA straight from its inner zips and gives them the same layout (`extract`, `finalise`, `report`) |

**Design rules.** No preprocessing step uses labels. Models never see time. Scaling uses only the start of
each case, which is always normal. Data are split by case (or run), never by window.

## Development history

**RCAEval (`prep_rcaeval.py`)**
- **2.0 → 2.0.1.** The quick test on real files failed on every case with traces: missing status codes are
  stored as pandas `<NA>`, which broke the error count. They are now treated as no error.
- **2.0.1 → 2.1 (22 November 2026).** Java and Go services start every log line with the same header (date,
  time, level, process id, thread). Drain groups lines by their first tokens, so the Train Ticket and Sock
  Shop templates were far too general. Version 2.1 removes the header before Drain, keeps the log level as its
  own field and masks fewer Java class names as identifiers. Only the logs were prepared again.

**LO2v2 (`prep_lo2v2.py`)**
- **Dataset choice (22 November 2026).** LO2v2 replaced the original LO2 release, because the original was
  superseded and the position and length of a test could give its label away. LO2v2 shuffles the tests and
  varies their length.
- **Step 0.** `inspect_lo2v2.py` showed that the 65 GB raw archive is not needed: the logs (2.9 GB) and the
  per-container metrics (1.3 GB) are separate files.
- **1.1 to 1.4.** Progress after every run. Seconds between tests marked as gaps (no metrics are collected in
  the pause between tests). Log files read line by line to keep memory low. Gap seconds left out of the
  error-test share in the report.
- One run (`LO2_run_1739710801`) is incomplete and has no normal test. It is kept but flagged, so 114 of the
  115 runs are used.

**LEMMA-RCA (`prep_lemma.py`)**
- **1.0 → 1.0.1.** `meta.json` kept the log and trace counters apart instead of adding them under one name.
  The prepared data did not change.
