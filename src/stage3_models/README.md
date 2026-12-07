# Stage 3 – Models

Notebook: `notebooks/03_models_split0.ipynb`. Results of the thesis run: `results/stage3_models/`.
Thesis Sections 3.5–3.7, 4.4 and 4.5.

| Script | What it does |
|---|---|
| `amsfuse_data.py` | Loads one prepared dataset at one window length, applies the data rules and checks them |
| `amsfuse_models.py` | The encoders (log MLP over DistilBERT vectors, TCN for metrics, GAT for traces), the token mixers, the four fusion methods (cross-modal attention, concatenation, gated, decision-level) and the detection head |
| `train.py` | `fit` trains one model, `evaluate` scores another dataset or removed signals, `finetune` trains a model a little further on a few target cases (few-shot transfer) |
| `baselines.py` | The single-signal baselines: Isolation Forest (metrics), DeepLog (logs), TraceAnomaly (traces) |
| `breakdown.py` | Test scores by fault type |
| `diagnose_lo2.py` | Checks with a simple balanced model whether the LO2v2 logs and metrics can tell its tests apart |

**Training settings (the same for every fusion model).** Balanced binary cross-entropy, Adam with learning
rate 0.001, batch 64, at most 30 epochs with early stopping on validation AUC-PR (patience 5), dropout 0.1,
modality dropout 0 or 0.2, seed 42. The settings were fixed in advance and not tuned for any model.

## Development history

- **train.py 1.0 (26 November 2026), first run on split 0.** All checks passed and every model trained. On
  RCAEval the fusion models were close to perfect, but on LO2v2 the model learned nothing (test AUROC 0.53).
- **LO2v2 diagnosis.** `diagnose_lo2.py` showed that the log input does separate the LO2v2 tests (AUROC 0.94
  with a simple balanced model), while the metrics hardly do. About 98% of LO2v2 windows are anomalous, so
  with the plain loss, always answering "anomaly" was already a low loss.
- **train.py 1.2.** The loss is balanced: each class gives half of the total weight. RCAEval results stayed
  the same, but LO2v2 still learned nothing.
- **train.py and amsfuse_models.py 1.3.** The log encoder began with a layer normalisation, which hid the tiny
  differences between LO2v2 windows. Each log input number is now standardised with the mean and standard
  deviation of the training windows. LO2v2 then learned (test AUROC 0.72). A run made by an older version is
  made again automatically. The model sizes are 259,585 (concatenation), 259,846 (decision-level), 284,801
  (AMSFuse) and 288,193 (gated) parameters.
- **After the final run (Stage 4).** A window with no signal at all (possible only at test time, when signals
  are removed) made the attention layer return an undefined value. Such a window now receives a defined
  "no information" score. Training is unchanged, so the version stays 1.3 (thesis Section 4.6.2).
- `train.py` also has options that were added for possible tuning of LO2v2 on validation data only
  (`--early-stop`, `--weight-decay`, `--no-test`). They were not used for the thesis results.
