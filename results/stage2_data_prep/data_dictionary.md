---
title: "AMSFuse – Stage 2 summary and data dictionary"
subtitle: "What the prepared data holds, and how Stage 3 should read it"
author: "Prakher Singhal (1229671) – MSc dissertation, LJMU"
date: "22 November 2026"
---

# 1. What this document is for

Stage 2 turned three raw datasets into one common format. This document says what that format is, file by file and column by column. It also lists the numbers from each run and the points that Stage 3 (model building) has to keep in mind.

Words used in this document:

- **Case.** One recording that the models see as a unit. In RCAEval a case is one fault injection (24 minutes). In LO2v2 a case is one run of 54 tests (about 1.7 hours). In LEMMA-RCA there is only one case (49 hours).
- **Service.** One microservice, for example `cart` or `reviews-v2`.
- **Kind.** One type of metric, for example `cpu` or `mem`. All datasets use the same 8 kinds in the same order.
- **Window.** A short slice of a case (10, 30 or 60 seconds). Models read one window at a time and give it an anomaly score.
- **Label.** 0 means normal and 1 means anomalous. −1 means "no label" (only in LO2v2, for the pauses between tests).
- **Template.** A log message with its changing parts (numbers, IDs) replaced by placeholders. The Drain tool groups similar log lines into templates.
- **Scaled value.** A metric value after the robust scaling described in Section 3. A value near 0 is normal for that case. A value of 3 or more is far from normal.

# 2. The three datasets at a glance

| | RCAEval RE2 | LO2v2 | LEMMA-RCA Product Review |
|---|---|---|---|
| Role in the thesis | Main dataset (RQ1, RQ2, RQ3a) | Transfer target (RQ3b) | Single-incident case study (RQ3b) |
| Systems | Online Boutique (OB), Sock Shop (SS), Train Ticket (TT) | Light-OAuth2 | Bookinfo, scenario 20220606 |
| Cases | 270 (90 per system) | 115 runs (114 used) | 1 |
| Length of a case | 1,440 s (24 minutes) | about 6,000 s | 177,001 s (49.2 hours) |
| Services | OB 12, SS 15, TT 68 | 8 | 8 |
| Metric kinds filled | all 8 (where the system has them) | cpu, mem, diskio | cpu, mem, workload, error |
| Logs | yes | yes | yes |
| Traces | OB and TT (not SS) | no | yes |
| What label 1 means | after the fault was injected | an error test is running | after the extra load started |
| Share of label 1 (30 s windows) | about 64% | about 98% | 52% |
| Window lengths | 10, 30, 60 s | 10, 30 s | 10, 30, 60 s |
| Splits | 5 repeated splits by case, 60/20/20, by fault type | 5 repeated splits by run, 60/20/20 | none (one case) |
| Script and version | prep_rcaeval.py 2.1 | prep_lo2v2.py 1.4 | prep_lemma.py 1.0 (1.0.1 has a naming fix only) |
| Licence | CC BY 4.0 | CC BY 4.0 | to be confirmed (two different licences shown) |

# 3. Rules used for every dataset

These rules are the same for all three datasets, so a model trained on one can be tested on another.

1. **One row per second.** Every signal is put on a grid of whole seconds, counted from the start of the case (second 0).
2. **Same service names everywhere.** A service has one name in metrics, logs and traces (for example `frontendservice` and `frontend` both become `frontend`).
3. **Robust scaling.** Each metric is scaled with asinh((x − median) / scale). The median and scale come only from the start of the case, which is always normal: the first 300 s for RCAEval and LO2v2, the first hour for LEMMA. The scale is the largest of 1.4826 × MAD, the standard deviation, 5% of the median and 0.001. Asinh keeps small values almost unchanged and squeezes very large ones, so one huge spike cannot dominate.
4. **Missing values.** Gaps of up to 5 s are filled with the last known value. Longer gaps are set to 0, and the mask M says the value was not observed (M = 0).
5. **Log cleaning.** The line header (date, time, level, thread) is removed and the level is kept as its own column. Changing parts are masked: numbers become `<NUM>`, IP addresses `<IP>`, IDs `<ID>`, and so on. Drain then groups the masked messages into templates.
6. **Log vectors.** Each template is turned into a 768-number vector by a frozen DistilBERT model (distilbert-base-uncased, mean over tokens, at most 64 tokens). "Frozen" means the model is used as it is and never trained, so the vectors are the same for all datasets.
7. **No labels in preparation.** No step looks at the labels, except the step that writes them.
8. **No time as an input.** Models never see the time or the window position. Within one case, normal always comes before faulty, so time alone would give the label away.
9. **Baseline windows are not used.** No window starts inside the scaling period.

# 4. Where the files are

All prepared data is in Google Drive under `MyDrive/AMSFuse/data/processed/`. The reports are under `MyDrive/AMSFuse/reports/` and copies of the reports are in `results/stage2_data_prep/` of this repository.

| Folder | What is inside |
|---|---|
| `rcaeval/ob/`, `rcaeval/ss/`, `rcaeval/tt/` | One folder per system. Each holds one sub-folder per case, plus the files for the whole system |
| `lo2v2/` | One sub-folder per run (`LO2_run_<number>/`), plus the files for the whole dataset |
| `lemma/` | One sub-folder for the case (`20220606/`), plus the files for the whole dataset |

In this document, the **dataset folder** means `rcaeval/<system>/`, `lo2v2/` or `lemma/`. The **case folder** means the sub-folder of one case or run.

**One difference to remember.** For RCAEval and LO2v2 the window files are in the dataset folder. For LEMMA they are in the case folder (`lemma/20220606/windows_*.parquet`), because there is only one case.

# 5. Files in each case folder

## 5.1 metrics_tensor.npz (all datasets)

A NumPy file with two arrays of the same shape: [seconds, services, kinds].

| Array | Type | Meaning |
|---|---|---|
| `X` | float16 | Scaled metric value. 0 where not observed |
| `M` | uint8 | 1 if the value was really measured (or filled across a gap of up to 5 s), 0 if not |

The services follow the order in `layout.json`. The kinds are always, in this order:

| Index | Kind | Meaning |
|---|---|---|
| 0 | cpu | CPU use |
| 1 | mem | Memory use |
| 2 | diskio | Disk reads and writes |
| 3 | socket | Open network connections |
| 4 | workload | Requests or traffic received |
| 5 | error | Error count or error rate |
| 6 | latency-50 | Median response time |
| 7 | latency-90 | Response time of the slowest 10% of requests |

A dataset that has no metric for a kind leaves that kind at M = 0 for every second. A model must use M, so that "not measured" is never read as "normal".

## 5.2 metrics_extra.npz (LO2v2 and LEMMA only)

The same two arrays and the same scaling, for metrics that do not fit the 8 kinds. The names are in `layout.json` under `extra_kinds`.

| Dataset | Extra metrics |
|---|---|
| LO2v2 | net_rx, net_tx (network bytes in and out), net_err (network errors), mem_fail (memory allocation failures) |
| LEMMA | net_rx_bytes, net_tx_bytes, net_rx_packets, net_tx_packets, and 9 Istio metrics (bytes, request durations, success rates, outgoing requests) |

These are not used by the main models, because RCAEval has no matching metrics. They are kept for the case study.

## 5.3 labels.parquet (LO2v2 and LEMMA only)

One row per second.

| Column | Type | Meaning |
|---|---|---|
| `sec` | int | Second from the start of the case |
| `label` | int8 | 0 normal, 1 anomalous, −1 no label (LO2v2 pause between tests) |
| `test` | text | LO2v2 only: the test running at that second, or "gap" |
| `test_idx` | int16 | LO2v2 only: position of the test in the run (−1 in a gap) |

RCAEval has no labels file, because its label depends only on the injection second (in `meta.json`).

## 5.4 logs_tpl.parquet (all datasets)

Log line counts, one row per second, service, template and level.

| Column | Type | Meaning |
|---|---|---|
| `sec` | int | Second from the start of the case |
| `svc_id` | int16 | Position of the service in `layout.json` (−1 if not in the list) |
| `tpl_id` | int32 | Template number, the row in `templates.parquet` and in `templates_emb.npy` |
| `lvl` | text | Level: DEBUG, INFO, WARN, ERROR, STACK (an exception line) or NONE (no level in the line) |
| `n` | int | How many lines of this kind were in that second |

## 5.5 logs_masked.parquet (RCAEval and LO2v2)

The step before templates: the same counts, but with the masked message text instead of `tpl_id`. It is kept so that the templates can be rebuilt without reading the raw data again. Stage 3 does not need it.

## 5.6 traces_svc.parquet (RCAEval OB and TT, LEMMA)

Trace spans summed up per second and service. A span is one step of one request inside one service.

| Column | Type | Meaning |
|---|---|---|
| `sec` | int | Second from the start of the case |
| `svc` | text | Service name |
| `svc_id` | int16 | Position of the service in `layout.json` |
| `n` | int | Number of spans that started in that second |
| `p50` | float | Median span duration |
| `p90` | float | Duration of the slowest 10% of spans |
| `n_err` | int | Spans marked as errors (HTTP 5xx or an error tag) |

Durations keep the unit of the source data: microseconds for LEMMA, and the unit of the `duration` column for RCAEval. Models use them only after scaling, so the unit does not matter inside one dataset.

## 5.7 traces_edge.parquet (RCAEval OB and TT, LEMMA)

Calls between services, per second. These are the edges of the service graph used by the GAT model.

| Column | Type | Meaning |
|---|---|---|
| `sec` | int | Second from the start of the case |
| `src`, `src_id` | text, int16 | Calling service |
| `dst`, `dst_id` | text, int16 | Called service |
| `n` | int | Number of calls in that second |
| `mean_dur` | float | Mean duration of those calls |

An edge is found only when a span's parent span is in the same data. This works well for RCAEval (94–98% of spans) and less well for LEMMA (27.5%), where parents are often stored in another file.

## 5.8 meta.json (all datasets)

Details of one case: start time, length, injection second (RCAEval) or fault second (LEMMA), fault type and faulty service (RCAEval), counts before and after each cleaning step, and the script version. It is used by the reports and to check the data. Models read only `inject_sec` (RCAEval) from it, to rebuild labels.

## 5.9 Other files in the case folder

`metrics.npz` and `metrics_columns.json` (RCAEval) hold the metrics before they were placed into the tensor. `error.txt` appears only if a case failed (none did). The `_parts/` folder (LEMMA) holds the pieces saved while reading the zips.

# 6. Files in each dataset folder

## 6.1 layout.json

The fixed order of services and kinds that all tensors use, plus the window settings and window counts. Stage 3 reads this file first.

## 6.2 templates.parquet and templates_emb.npy

| File | Content |
|---|---|
| `templates.parquet` | `tpl_id`, `template` (the text with placeholders), `total_count` (lines over all cases) |
| `templates_emb.npy` | Array [templates, 768], float16. Row i is the DistilBERT vector of template i |
| `templates_emb.json` | How the vectors were made (model, pooling, length, time taken) |

Template numbers are only valid inside one dataset folder. Template 5 in Sock Shop is not template 5 in Train Ticket. For transfer between systems, the models use the vectors, not the numbers.

## 6.3 windows_{W}s.parquet

One row per window. W is 10, 30 or 60.

| Column | Datasets | Meaning |
|---|---|---|
| `case` | all | Case name (the case folder name) |
| `start`, `end` | all | First second and the second after the last one |
| `label` | all | RCAEval and LEMMA: 1 if the window ends after the fault starts. LO2v2: the label of the test that covers most of the window, −1 if the window is all gap |
| `transition` | RCAEval, LEMMA | 1 if the fault starts inside the window |
| `mixed` | LO2v2 | 1 if the window covers two tests, or more than 20% of it is a gap |
| `test_idx` | LO2v2 | The test that covers most of the window |
| `gap_share` | LO2v2 | Share of the window that is in a gap |

**Transition and mixed windows are left out of training and evaluation.** They hold both normal and anomalous seconds, so their label is not clear.

Windows move forward by a fixed step: 5 s for 10 s windows, 10 s for 30 s windows and 20 s for 60 s windows. This means windows overlap. Two windows that overlap are never in different parts of a split, because splits are made by case.

## 6.4 splits.json (RCAEval and LO2v2)

A list of 5 splits. Each split has three lists of case names: `train` (60%), `val` (20%) and `test` (20%). The seeds are 42 to 46.

- RCAEval: each fault type is split separately, so every part holds every fault type.
- LO2v2: runs are split at random.

Results in Stage 4 are the mean and spread over the 5 splits.

# 7. Results of the preparation runs

## 7.1 RCAEval RE2 (version 2.1, 21–22 November 2026)

| Item | OB | SS | TT |
|---|---|---|---|
| Cases prepared | 90 | 90 | 90 |
| Services | 12 | 15 | 68 |
| Metric columns kept (constant columns dropped) | 76 (8) | 83 (1) | 359 (22) |
| Missing metric values after the 5 s fill | 0.35% | 0.78% | 0.45% |
| Log lines | 15.1 million | 7.6 million | 21.0 million |
| Unique masked messages → templates | 2,346 → 113 | 748,868 → 459 | 11,292 → 3,590 |
| Trace spans kept (share with a parent) | 34.4 million (93.8%) | no traces | 67.3 million (97.6%) |
| 10 s / 30 s / 60 s windows | 20,240 / 9,985 / 4,902 | 20,430 / 10,080 / 4,950 | 20,430 / 10,080 / 4,950 |
| Share of label 1 (30 s) | 63.9% | 64.3% | 64.3% |

Checks: no case is in two parts of a split, no window is inside the baseline, and the time-only control AUC is 1.0 in every split (as expected, see rule 8).

## 7.2 LO2v2 (version 1.4, 22 November 2026)

| Item | Value |
|---|---|
| Runs prepared | 115 of 115 (114 used, see Section 8) |
| Tests per run | 54: one normal test ("correct") and 53 error tests |
| Log lines | 103.0 million |
| Unique masked messages → templates | 698,635 → 135 |
| Missing metric values after filling | 5.0%, all in the pauses between tests |
| 10 s windows | 132,305, of which 113,958 clean, of which 1,966 normal |
| 30 s windows | 65,947, of which 49,843 clean, of which 853 normal |

Checks: no run is in two parts of a split. Test length (AUC 0.53), test position (AUC 0.49) and time (AUC 0.50 to 0.63) do not predict the label well, which shows that LO2v2 fixed the ordering problem of the earlier LO2 release.

## 7.3 LEMMA-RCA scenario 20220606 (version 1.0, 22 November 2026)

| Item | Value |
|---|---|
| Length | 177,001 s: 86,400 s normal, 90,601 s after the extra load started |
| Services | details-v1, mongodb-v1, productpage-v1, ratings-v1, ratings-v2, reviews-v1, reviews-v2, reviews-v3 |
| Metric values present | 98–100% of seconds |
| Log lines kept | 11.8 million (book-info namespace only) |
| Unique masked messages → templates | 378 → 108 |
| Trace spans | 9.9 million, 27.5% with a parent found, 9 service edges |
| 10 s / 30 s / 60 s windows | 34,679 / 17,338 / 8,668 |
| Share of label 1 | 52.3% |

The timeline of the incident:

| Time (UTC) | What happens |
|---|---|
| 3 June 09:30 – 4 June 09:30 | Normal |
| 4 June 09:30 – 20:00 | Extra load: five times the traffic, higher CPU, no errors |
| 4 June 20:00 – 5 June 10:30 | Failure: productpage, reviews-v2 and reviews-v3 return errors, then traffic drops below normal |

# 8. Points Stage 3 must follow

1. **Read `layout.json` first.** It gives the order of services and kinds for every tensor in that dataset folder.
2. **Use the mask M.** A value with M = 0 was not measured. The model must know this, so that missing kinds are not read as normal.
3. **Leave out transition (RCAEval, LEMMA) and mixed (LO2v2) windows,** and LO2v2 windows with label −1.
4. **Leave out LO2_run_1739710801.** It has only 17 tests and no normal test. It is still in the prepared data, so the loader must skip it. This leaves 114 runs.
5. **Never give time or window position to a model.**
6. **Use AUROC and AUPRC as the main measures.** The share of label 1 is very different between datasets (64%, 98%, 52%), so accuracy and a fixed threshold would mislead. A threshold learned on RCAEval cannot be copied to LO2v2 or LEMMA.
7. **Use template vectors, not template numbers, across systems.** Numbers are only valid inside one dataset folder.
8. **Sock Shop has no traces.** A trace model gets no input there, which is the real-world case of a missing signal (RQ2).
9. **LEMMA is one incident.** It is used to show how the models behave over a long real incident, not for statistics. Report it with two labels: from the start of the extra load (the current label) and from the first errors (4 June 20:00 UTC, second 124,200). The second label can be made from the timestamps.

# 9. Open questions for Stage 3

| Question | Why it matters | Current choice |
|---|---|---|
| Should HTTP status codes be kept during log masking? | At present a 503 answer and a 200 answer give the same template, so the logs cannot show HTTP errors. Keeping the codes would help LEMMA and Sock Shop, but in LO2v2 the error tests are defined by their HTTP code, so the task there would become too easy | Codes are masked in all datasets |
| How should LEMMA's memory growth be handled? | Memory rises slowly through the normal day, so a memory-based score may flag the late normal hours | Report it in the case study, no change to the data |
| Should 60 s windows be used for LO2v2? | Tests last 20 to 180 s, so 60 s windows would often cover two tests | Only 10 s and 30 s windows |

# 10. Scripts that made the data

| Script | What it does |
|---|---|
| `04_code/stage2_data_prep/prep_rcaeval.py` | RCAEval: per-case preparation, then layout, templates, windows and splits per system, then the report |
| `04_code/stage2_data_prep/rcaeval_io.py` | Readers for the RCAEval files, shared with Stage 1 |
| `04_code/stage2_data_prep/eda_deep.py` | Deeper EDA on the prepared RCAEval data (four figures) |
| `04_code/stage2_data_prep/embed_templates.py` | DistilBERT vectors for the templates of every dataset |
| `04_code/stage2_data_prep/inspect_lo2v2.py`, `prep_lo2v2.py` | LO2v2: look inside the zips, then prepare |
| `04_code/stage2_data_prep/inspect_lemma.py`, `prep_lemma.py` | LEMMA-RCA: look inside the zips, then prepare |

The full history of each step, with the bugs found and fixed, is in `00_admin/AMSFuse_Project_Stage_Log.md`.
