# AMSFuse – Stage 4 results

Made by stats.py from 171 runs (718 evaluations, 120 few-shot runs). All values are on test windows. AUPRC is the main measure. ± is the standard deviation over the splits.


## RQ1 – test results per system and method

| system | method | splits | AUPRC | AUPRC 95% CI | AUROC | F1 |
|---|---|---|---|---|---|---|
| Online Boutique | AMSFuse (cross-modal attention) | 5 | 0.9998 ± 0.0003 (n=5) | 0.9997 – 1.0000 | 0.9997 ± 0.0005 (n=5) | 0.9965 ± 0.0043 (n=5) |
| Online Boutique | Concatenation | 5 | 0.9999 ± 0.0002 (n=5) | 0.9998 – 1.0000 | 0.9998 ± 0.0003 (n=5) | 0.9966 ± 0.0036 (n=5) |
| Online Boutique | Gated | 5 | 0.9998 ± 0.0004 (n=5) | 0.9995 – 0.9999 | 0.9995 ± 0.0008 (n=5) | 0.9961 ± 0.0049 (n=5) |
| Online Boutique | Decision-level | 5 | 0.9999 ± 0.0002 (n=5) | 0.9993 – 1.0000 | 0.9998 ± 0.0003 (n=5) | 0.9962 ± 0.0047 (n=5) |
| Online Boutique | Isolation Forest (metrics) | 5 | 0.9735 ± 0.0127 (n=5) | 0.9617 – 0.9837 | 0.9551 ± 0.0183 (n=5) | 0.9107 ± 0.0188 (n=5) |
| Online Boutique | DeepLog (logs) | 5 | 0.8494 ± 0.0224 (n=5) | 0.8146 – 0.8775 | 0.7512 ± 0.0271 (n=5) | 0.7732 ± 0.0065 (n=5) |
| Online Boutique | TraceAnomaly (traces) | 5 | 0.9099 ± 0.0285 (n=5) | 0.8817 – 0.9330 | 0.8377 ± 0.0476 (n=5) | 0.7611 ± 0.0640 (n=5) |
| Sock Shop | AMSFuse (cross-modal attention) | 5 | 0.9990 ± 0.0011 (n=5) | 0.9959 – 0.9994 | 0.9981 ± 0.0021 (n=5) | 0.9781 ± 0.0117 (n=5) |
| Sock Shop | Concatenation | 5 | 0.9979 ± 0.0022 (n=5) | 0.9952 – 0.9995 | 0.9957 ± 0.0048 (n=5) | 0.9800 ± 0.0153 (n=5) |
| Sock Shop | Gated | 5 | 0.9991 ± 0.0008 (n=5) | 0.9932 – 0.9994 | 0.9984 ± 0.0015 (n=5) | 0.9787 ± 0.0160 (n=5) |
| Sock Shop | Decision-level | 5 | 0.9940 ± 0.0120 (n=5) | 0.9843 – 0.9996 | 0.9856 ± 0.0297 (n=5) | 0.9744 ± 0.0250 (n=5) |
| Sock Shop | Isolation Forest (metrics) | 5 | 0.9745 ± 0.0056 (n=5) | 0.9596 – 0.9820 | 0.9583 ± 0.0099 (n=5) | 0.9202 ± 0.0141 (n=5) |
| Sock Shop | DeepLog (logs) | 5 | 0.8376 ± 0.0408 (n=5) | 0.7941 – 0.8600 | 0.7225 ± 0.0504 (n=5) | 0.7784 ± 0.0008 (n=5) |
| Train Ticket | AMSFuse (cross-modal attention) | 5 | 0.9980 ± 0.0020 (n=5) | 0.9921 – 0.9991 | 0.9960 ± 0.0041 (n=5) | 0.9830 ± 0.0108 (n=5) |
| Train Ticket | Concatenation | 5 | 0.9972 ± 0.0028 (n=5) | 0.9930 – 0.9994 | 0.9941 ± 0.0062 (n=5) | 0.9793 ± 0.0127 (n=5) |
| Train Ticket | Gated | 5 | 0.9977 ± 0.0023 (n=5) | 0.9930 – 0.9989 | 0.9953 ± 0.0048 (n=5) | 0.9827 ± 0.0125 (n=5) |
| Train Ticket | Decision-level | 5 | 0.9977 ± 0.0021 (n=5) | 0.9947 – 0.9996 | 0.9952 ± 0.0046 (n=5) | 0.9819 ± 0.0110 (n=5) |
| Train Ticket | Isolation Forest (metrics) | 5 | 0.9463 ± 0.0189 (n=5) | 0.9291 – 0.9607 | 0.9058 ± 0.0324 (n=5) | 0.8573 ± 0.0351 (n=5) |
| Train Ticket | DeepLog (logs) | 5 | 0.8019 ± 0.0204 (n=5) | 0.7657 – 0.8315 | 0.6769 ± 0.0407 (n=5) | 0.7625 ± 0.0227 (n=5) |
| Train Ticket | TraceAnomaly (traces) | 5 | 0.9223 ± 0.0348 (n=5) | 0.8980 – 0.9459 | 0.8713 ± 0.0493 (n=5) | 0.8455 ± 0.0102 (n=5) |


## RQ1 – AMSFuse against each other method

| system | AMSFuse vs | splits | mean AUPRC difference | paired 95% CI | Wilcoxon p | effect size (r) |
|---|---|---|---|---|---|---|
| Online Boutique | Concatenation | 5 | -0.0001 | -0.0003 – 0.0000 | 0.125 | -1.0 |
| Online Boutique | Gated | 5 | 0.0001 | -0.0000 – 0.0002 | 0.625 | 0.4 |
| Online Boutique | Decision-level | 5 | -0.0001 | -0.0002 – 0.0000 | 0.125 | -1.0 |
| Online Boutique | Isolation Forest (metrics) | 5 | 0.0263 | 0.0157 – 0.0368 | 0.0625 | 1.0 |
| Online Boutique | DeepLog (logs) | 5 | 0.1505 | 0.1204 – 0.1808 | 0.0625 | 1.0 |
| Online Boutique | TraceAnomaly (traces) | 5 | 0.0899 | 0.0667 – 0.1157 | 0.0625 | 1.0 |
| Sock Shop | Concatenation | 5 | 0.001 | -0.0003 – 0.0026 | 0.3125 | 0.6 |
| Sock Shop | Gated | 5 | -0.0002 | -0.0008 – 0.0004 | 0.625 | -0.333 |
| Sock Shop | Decision-level | 5 | 0.0049 | -0.0002 – 0.0122 | 0.625 | 0.333 |
| Sock Shop | Isolation Forest (metrics) | 5 | 0.0245 | 0.0144 – 0.0343 | 0.0625 | 1.0 |
| Sock Shop | DeepLog (logs) | 5 | 0.1613 | 0.1313 – 0.1909 | 0.0625 | 1.0 |
| Train Ticket | Concatenation | 5 | 0.0008 | 0.0001 – 0.0018 | 0.1875 | 0.733 |
| Train Ticket | Gated | 5 | 0.0003 | -0.0001 – 0.0009 | 0.3125 | 0.6 |
| Train Ticket | Decision-level | 5 | 0.0003 | -0.0003 – 0.0010 | 0.3125 | 0.6 |
| Train Ticket | Isolation Forest (metrics) | 5 | 0.0517 | 0.0368 – 0.0671 | 0.0625 | 1.0 |
| Train Ticket | DeepLog (logs) | 5 | 0.1961 | 0.1664 – 0.2322 | 0.0625 | 1.0 |
| Train Ticket | TraceAnomaly (traces) | 5 | 0.0757 | 0.0523 – 0.0983 | 0.0625 | 1.0 |
| All RCAEval systems | Concatenation | 15 | 0.0006 |  | 0.1981 | 0.39 |
| All RCAEval systems | Gated | 15 | 0.0001 |  | 0.5098 | 0.2 |
| All RCAEval systems | Decision-level | 15 | 0.0017 |  | 0.4703 | 0.219 |
| All RCAEval systems | Isolation Forest (metrics) | 15 | 0.0342 |  | 0.0001 | 1.0 |
| All RCAEval systems | DeepLog (logs) | 15 | 0.1693 |  | 0.0001 | 1.0 |


## RQ1 – do the four fusion methods differ? (Friedman test)

| blocks | Friedman chi-square | p | note |
|---|---|---|---|
| 15 | 1.114 | 0.7736 |  |
|  |  |  | mean rank AMSFuse (cross-modal attention): 2.50 (1 = best) |
|  |  |  | mean rank Concatenation: 2.77 (1 = best) |
|  |  |  | mean rank Gated: 2.43 (1 = best) |
|  |  |  | mean rank Decision-level: 2.30 (1 = best) |


## RQ2 – signals removed at test time

| system | method | modality dropout | removed at test time | AUPRC | drop from full |
|---|---|---|---|---|---|
| Online Boutique | AMSFuse (cross-modal attention) | off | logs | 0.9998 ± 0.0003 (n=5) | 0.0 |
| Online Boutique | AMSFuse (cross-modal attention) | off | logs + metrics | 0.9230 ± 0.0170 (n=5) | 0.0769 |
| Online Boutique | AMSFuse (cross-modal attention) | off | logs + traces | 0.9998 ± 0.0004 (n=5) | 0.0 |
| Online Boutique | AMSFuse (cross-modal attention) | off | metrics | 0.9155 ± 0.0258 (n=5) | 0.0843 |
| Online Boutique | AMSFuse (cross-modal attention) | off | metrics + traces | 0.6943 ± 0.0327 (n=5) | 0.3055 |
| Online Boutique | AMSFuse (cross-modal attention) | off | nothing (all signals) | 0.9998 ± 0.0003 (n=5) | 0.0 |
| Online Boutique | AMSFuse (cross-modal attention) | off | traces | 0.9999 ± 0.0001 (n=5) | -0.0001 |
| Online Boutique | AMSFuse (cross-modal attention) | on (0.2) | logs | 0.9997 ± 0.0004 (n=5) | 0.0001 |
| Online Boutique | AMSFuse (cross-modal attention) | on (0.2) | logs + metrics | 0.9418 ± 0.0205 (n=5) | 0.058 |
| Online Boutique | AMSFuse (cross-modal attention) | on (0.2) | logs + traces | 0.9980 ± 0.0033 (n=5) | 0.0018 |
| Online Boutique | AMSFuse (cross-modal attention) | on (0.2) | metrics | 0.9452 ± 0.0187 (n=5) | 0.0546 |
| Online Boutique | AMSFuse (cross-modal attention) | on (0.2) | metrics + traces | 0.7747 ± 0.0505 (n=5) | 0.2252 |
| Online Boutique | AMSFuse (cross-modal attention) | on (0.2) | nothing (all signals) | 0.9998 ± 0.0003 (n=5) | 0.0 |
| Online Boutique | AMSFuse (cross-modal attention) | on (0.2) | traces | 0.9998 ± 0.0004 (n=5) | 0.0001 |
| Online Boutique | Concatenation | off | logs | 0.9999 ± 0.0002 (n=5) | 0.0001 |
| Online Boutique | Concatenation | off | logs + metrics | 0.9252 ± 0.0335 (n=5) | 0.0747 |
| Online Boutique | Concatenation | off | logs + traces | 0.9999 ± 0.0003 (n=5) | 0.0001 |
| Online Boutique | Concatenation | off | metrics | 0.9290 ± 0.0316 (n=5) | 0.0709 |
| Online Boutique | Concatenation | off | metrics + traces | 0.7013 ± 0.0405 (n=5) | 0.2986 |
| Online Boutique | Concatenation | off | nothing (all signals) | 0.9999 ± 0.0002 (n=5) | 0.0 |
| Online Boutique | Concatenation | off | traces | 0.9999 ± 0.0002 (n=5) | 0.0 |
| Online Boutique | Concatenation | on (0.2) | logs | 0.9998 ± 0.0004 (n=5) | 0.0001 |
| Online Boutique | Concatenation | on (0.2) | logs + metrics | 0.9422 ± 0.0219 (n=5) | 0.0577 |
| Online Boutique | Concatenation | on (0.2) | logs + traces | 0.9997 ± 0.0005 (n=5) | 0.0001 |
| Online Boutique | Concatenation | on (0.2) | metrics | 0.9457 ± 0.0216 (n=5) | 0.0542 |
| Online Boutique | Concatenation | on (0.2) | metrics + traces | 0.7655 ± 0.0314 (n=5) | 0.2344 |
| Online Boutique | Concatenation | on (0.2) | nothing (all signals) | 0.9999 ± 0.0002 (n=5) | 0.0 |
| Online Boutique | Concatenation | on (0.2) | traces | 0.9999 ± 0.0002 (n=5) | -0.0 |
| Online Boutique | Decision-level | off | logs | 0.9999 ± 0.0002 (n=5) | 0.0 |
| Online Boutique | Decision-level | off | logs + metrics | 0.9418 ± 0.0162 (n=5) | 0.0581 |
| Online Boutique | Decision-level | off | logs + traces | 0.9990 ± 0.0017 (n=5) | 0.0009 |
| Online Boutique | Decision-level | off | metrics | 0.9323 ± 0.0291 (n=5) | 0.0676 |
| Online Boutique | Decision-level | off | metrics + traces | 0.7077 ± 0.0245 (n=5) | 0.2922 |
| Online Boutique | Decision-level | off | nothing (all signals) | 0.9999 ± 0.0002 (n=5) | 0.0 |
| Online Boutique | Decision-level | off | traces | 0.9999 ± 0.0002 (n=5) | 0.0 |
| Online Boutique | Decision-level | on (0.2) | logs | 0.9998 ± 0.0003 (n=5) | 0.0 |
| Online Boutique | Decision-level | on (0.2) | logs + metrics | 0.9477 ± 0.0151 (n=5) | 0.0522 |
| Online Boutique | Decision-level | on (0.2) | logs + traces | 0.9998 ± 0.0002 (n=5) | 0.0 |
| Online Boutique | Decision-level | on (0.2) | metrics | 0.9437 ± 0.0199 (n=5) | 0.0561 |
| Online Boutique | Decision-level | on (0.2) | metrics + traces | 0.7889 ± 0.0396 (n=5) | 0.211 |
| Online Boutique | Decision-level | on (0.2) | nothing (all signals) | 0.9999 ± 0.0002 (n=5) | 0.0 |
| Online Boutique | Decision-level | on (0.2) | traces | 0.9998 ± 0.0002 (n=5) | 0.0 |
| Online Boutique | Gated | off | logs | 0.9998 ± 0.0005 (n=5) | 0.0 |
| Online Boutique | Gated | off | logs + metrics | 0.9320 ± 0.0225 (n=5) | 0.0678 |
| Online Boutique | Gated | off | logs + traces | 0.9996 ± 0.0006 (n=5) | 0.0002 |
| Online Boutique | Gated | off | metrics | 0.9268 ± 0.0408 (n=5) | 0.0729 |
| Online Boutique | Gated | off | metrics + traces | 0.7195 ± 0.0270 (n=5) | 0.2803 |
| Online Boutique | Gated | off | nothing (all signals) | 0.9998 ± 0.0004 (n=5) | 0.0 |
| Online Boutique | Gated | off | traces | 0.9998 ± 0.0003 (n=5) | -0.0 |
| Online Boutique | Gated | on (0.2) | logs | 0.9998 ± 0.0004 (n=5) | 0.0 |
| Online Boutique | Gated | on (0.2) | logs + metrics | 0.9350 ± 0.0290 (n=5) | 0.0648 |
| Online Boutique | Gated | on (0.2) | logs + traces | 0.9995 ± 0.0005 (n=5) | 0.0003 |
| Online Boutique | Gated | on (0.2) | metrics | 0.9342 ± 0.0286 (n=5) | 0.0656 |
| Online Boutique | Gated | on (0.2) | metrics + traces | 0.7771 ± 0.0430 (n=5) | 0.2227 |
| Online Boutique | Gated | on (0.2) | nothing (all signals) | 0.9998 ± 0.0003 (n=5) | 0.0 |
| Online Boutique | Gated | on (0.2) | traces | 0.9999 ± 0.0002 (n=5) | -0.0001 |
| Sock Shop | AMSFuse (cross-modal attention) | off | logs | 0.9961 ± 0.0037 (n=5) | 0.0028 |
| Sock Shop | AMSFuse (cross-modal attention) | off | metrics | 0.7312 ± 0.0166 (n=5) | 0.2678 |
| Sock Shop | AMSFuse (cross-modal attention) | off | nothing (all signals) | 0.9990 ± 0.0011 (n=5) | 0.0 |
| Sock Shop | Concatenation | off | logs | 0.9978 ± 0.0021 (n=5) | 0.0001 |
| Sock Shop | Concatenation | off | metrics | 0.7322 ± 0.0212 (n=5) | 0.2658 |
| Sock Shop | Concatenation | off | nothing (all signals) | 0.9979 ± 0.0022 (n=5) | 0.0 |
| Sock Shop | Decision-level | off | logs | 0.9982 ± 0.0020 (n=5) | -0.0042 |
| Sock Shop | Decision-level | off | metrics | 0.7249 ± 0.0360 (n=5) | 0.2691 |
| Sock Shop | Decision-level | off | nothing (all signals) | 0.9940 ± 0.0120 (n=5) | 0.0 |
| Sock Shop | Gated | off | logs | 0.9966 ± 0.0047 (n=5) | 0.0025 |
| Sock Shop | Gated | off | metrics | 0.7312 ± 0.0214 (n=5) | 0.268 |
| Sock Shop | Gated | off | nothing (all signals) | 0.9991 ± 0.0008 (n=5) | 0.0 |
| Train Ticket | AMSFuse (cross-modal attention) | off | logs | 0.9979 ± 0.0017 (n=5) | 0.0001 |
| Train Ticket | AMSFuse (cross-modal attention) | off | logs + metrics | 0.9554 ± 0.0136 (n=5) | 0.0426 |
| Train Ticket | AMSFuse (cross-modal attention) | off | logs + traces | 0.9974 ± 0.0014 (n=5) | 0.0007 |
| Train Ticket | AMSFuse (cross-modal attention) | off | metrics | 0.9634 ± 0.0137 (n=5) | 0.0346 |
| Train Ticket | AMSFuse (cross-modal attention) | off | metrics + traces | 0.6392 ± 0.0132 (n=4) | 0.3588 |
| Train Ticket | AMSFuse (cross-modal attention) | off | nothing (all signals) | 0.9980 ± 0.0020 (n=5) | 0.0 |
| Train Ticket | AMSFuse (cross-modal attention) | off | traces | 0.9975 ± 0.0013 (n=5) | 0.0005 |
| Train Ticket | AMSFuse (cross-modal attention) | on (0.2) | logs | 0.9983 ± 0.0013 (n=5) | 0.0002 |
| Train Ticket | AMSFuse (cross-modal attention) | on (0.2) | logs + metrics | 0.9755 ± 0.0124 (n=5) | 0.023 |
| Train Ticket | AMSFuse (cross-modal attention) | on (0.2) | logs + traces | 0.9976 ± 0.0007 (n=5) | 0.0009 |
| Train Ticket | AMSFuse (cross-modal attention) | on (0.2) | metrics | 0.9803 ± 0.0117 (n=5) | 0.0182 |
| Train Ticket | AMSFuse (cross-modal attention) | on (0.2) | metrics + traces | 0.6407 ± 0.0240 (n=4) | 0.3578 |
| Train Ticket | AMSFuse (cross-modal attention) | on (0.2) | nothing (all signals) | 0.9985 ± 0.0013 (n=5) | 0.0 |
| Train Ticket | AMSFuse (cross-modal attention) | on (0.2) | traces | 0.9973 ± 0.0012 (n=5) | 0.0012 |
| Train Ticket | Concatenation | off | logs | 0.9971 ± 0.0024 (n=5) | 0.0002 |
| Train Ticket | Concatenation | off | logs + metrics | 0.9580 ± 0.0188 (n=5) | 0.0392 |
| Train Ticket | Concatenation | off | logs + traces | 0.9963 ± 0.0023 (n=5) | 0.0009 |
| Train Ticket | Concatenation | off | metrics | 0.9608 ± 0.0172 (n=5) | 0.0365 |
| Train Ticket | Concatenation | off | metrics + traces | 0.6416 ± 0.0114 (n=5) | 0.3556 |
| Train Ticket | Concatenation | off | nothing (all signals) | 0.9972 ± 0.0028 (n=5) | 0.0 |
| Train Ticket | Concatenation | off | traces | 0.9964 ± 0.0023 (n=5) | 0.0008 |
| Train Ticket | Concatenation | on (0.2) | logs | 0.9988 ± 0.0009 (n=5) | 0.0 |
| Train Ticket | Concatenation | on (0.2) | logs + metrics | 0.9752 ± 0.0132 (n=5) | 0.0236 |
| Train Ticket | Concatenation | on (0.2) | logs + traces | 0.9983 ± 0.0006 (n=5) | 0.0004 |
| Train Ticket | Concatenation | on (0.2) | metrics | 0.9815 ± 0.0141 (n=5) | 0.0173 |
| Train Ticket | Concatenation | on (0.2) | metrics + traces | 0.6345 ± 0.0118 (n=5) | 0.3643 |
| Train Ticket | Concatenation | on (0.2) | nothing (all signals) | 0.9988 ± 0.0008 (n=5) | 0.0 |
| Train Ticket | Concatenation | on (0.2) | traces | 0.9980 ± 0.0005 (n=5) | 0.0008 |
| Train Ticket | Decision-level | off | logs | 0.9977 ± 0.0018 (n=5) | 0.0 |
| Train Ticket | Decision-level | off | logs + metrics | 0.9685 ± 0.0160 (n=5) | 0.0292 |
| Train Ticket | Decision-level | off | logs + traces | 0.9967 ± 0.0023 (n=5) | 0.0011 |
| Train Ticket | Decision-level | off | metrics | 0.9693 ± 0.0156 (n=5) | 0.0284 |
| Train Ticket | Decision-level | off | metrics + traces | 0.6426 ± 0.0205 (n=5) | 0.3551 |
| Train Ticket | Decision-level | off | nothing (all signals) | 0.9977 ± 0.0021 (n=5) | 0.0 |
| Train Ticket | Decision-level | off | traces | 0.9968 ± 0.0021 (n=5) | 0.001 |
| Train Ticket | Decision-level | on (0.2) | logs | 0.9984 ± 0.0015 (n=5) | -0.0 |
| Train Ticket | Decision-level | on (0.2) | logs + metrics | 0.9787 ± 0.0127 (n=5) | 0.0197 |
| Train Ticket | Decision-level | on (0.2) | logs + traces | 0.9966 ± 0.0015 (n=5) | 0.0018 |
| Train Ticket | Decision-level | on (0.2) | metrics | 0.9810 ± 0.0128 (n=5) | 0.0173 |
| Train Ticket | Decision-level | on (0.2) | metrics + traces | 0.6354 ± 0.0150 (n=5) | 0.363 |
| Train Ticket | Decision-level | on (0.2) | nothing (all signals) | 0.9984 ± 0.0015 (n=5) | 0.0 |
| Train Ticket | Decision-level | on (0.2) | traces | 0.9974 ± 0.0016 (n=5) | 0.001 |
| Train Ticket | Gated | off | logs | 0.9975 ± 0.0021 (n=5) | 0.0002 |
| Train Ticket | Gated | off | logs + metrics | 0.9546 ± 0.0153 (n=5) | 0.043 |
| Train Ticket | Gated | off | logs + traces | 0.9929 ± 0.0067 (n=5) | 0.0047 |
| Train Ticket | Gated | off | metrics | 0.9612 ± 0.0193 (n=5) | 0.0364 |
| Train Ticket | Gated | off | metrics + traces | 0.6327 ± 0.0175 (n=5) | 0.365 |
| Train Ticket | Gated | off | nothing (all signals) | 0.9977 ± 0.0023 (n=5) | 0.0 |
| Train Ticket | Gated | off | traces | 0.9965 ± 0.0027 (n=5) | 0.0012 |
| Train Ticket | Gated | on (0.2) | logs | 0.9979 ± 0.0016 (n=5) | -0.0001 |
| Train Ticket | Gated | on (0.2) | logs + metrics | 0.9745 ± 0.0138 (n=5) | 0.0233 |
| Train Ticket | Gated | on (0.2) | logs + traces | 0.9961 ± 0.0027 (n=5) | 0.0017 |
| Train Ticket | Gated | on (0.2) | metrics | 0.9799 ± 0.0136 (n=5) | 0.0179 |
| Train Ticket | Gated | on (0.2) | metrics + traces | 0.6444 ± 0.0240 (n=5) | 0.3534 |
| Train Ticket | Gated | on (0.2) | nothing (all signals) | 0.9978 ± 0.0019 (n=5) | 0.0 |
| Train Ticket | Gated | on (0.2) | traces | 0.9971 ± 0.0018 (n=5) | 0.0006 |


## RQ3a – transfer between Online Boutique and Train Ticket

| from -> to | method | zero-shot AUPRC | few-shot k=5 AUPRC | few-shot k=10 AUPRC | trained on the target (reference) |
|---|---|---|---|---|---|
| Online Boutique -> Train Ticket | AMSFuse (cross-modal attention) | 0.9636 ± 0.0114 (n=5) | 0.9599 ± 0.0129 (n=5) | 0.9676 ± 0.0219 (n=5) | 0.9980 ± 0.0020 (n=5) |
| Online Boutique -> Train Ticket | Concatenation | 0.9695 ± 0.0098 (n=5) | 0.9687 ± 0.0070 (n=5) | 0.9747 ± 0.0146 (n=5) | 0.9972 ± 0.0028 (n=5) |
| Online Boutique -> Train Ticket | Gated | 0.9640 ± 0.0118 (n=5) | 0.9680 ± 0.0147 (n=5) | 0.9732 ± 0.0150 (n=5) | 0.9977 ± 0.0023 (n=5) |
| Online Boutique -> Train Ticket | Decision-level | 0.9643 ± 0.0109 (n=5) | 0.9640 ± 0.0126 (n=5) | 0.9708 ± 0.0186 (n=5) | 0.9977 ± 0.0021 (n=5) |
| Train Ticket -> Online Boutique | AMSFuse (cross-modal attention) | 0.9964 ± 0.0025 (n=5) | 0.9950 ± 0.0026 (n=5) | 0.9953 ± 0.0046 (n=5) | 0.9998 ± 0.0003 (n=5) |
| Train Ticket -> Online Boutique | Concatenation | 0.9964 ± 0.0017 (n=5) | 0.9967 ± 0.0013 (n=5) | 0.9975 ± 0.0023 (n=5) | 0.9999 ± 0.0002 (n=5) |
| Train Ticket -> Online Boutique | Gated | 0.9941 ± 0.0038 (n=5) | 0.9951 ± 0.0029 (n=5) | 0.9959 ± 0.0033 (n=5) | 0.9998 ± 0.0004 (n=5) |
| Train Ticket -> Online Boutique | Decision-level | 0.9939 ± 0.0048 (n=5) | 0.9962 ± 0.0029 (n=5) | 0.9977 ± 0.0023 (n=5) | 0.9999 ± 0.0002 (n=5) |


## RQ3b – logs and metrics: transfer to LO2v2 and the LEMMA case study

| trained on (logs + metrics) | method | LO2v2 zero-shot AUPRC | LO2v2 zero-shot AUROC | LO2v2 few-shot k=5 AUROC | LO2v2 few-shot k=10 AUROC | LEMMA AUROC (label: load start) | LEMMA AUROC (label: first errors) |
|---|---|---|---|---|---|---|---|
| Train Ticket | AMSFuse (cross-modal attention) | 0.9808 ± 0.0022 (n=5) | 0.4818 ± 0.0571 (n=5) | 0.6171 ± 0.0730 (n=5) | 0.6626 ± 0.0365 (n=5) | 0.4435 ± 0.4105 (n=5) | 0.5948 ± 0.5361 (n=5) |
| Train Ticket | Concatenation | 0.9807 ± 0.0016 (n=5) | 0.4793 ± 0.0571 (n=5) | 0.5933 ± 0.0794 (n=5) | 0.6269 ± 0.0763 (n=5) | 0.6506 ± 0.1599 (n=5) | 0.7512 ± 0.3172 (n=5) |
| Train Ticket | Gated | 0.9805 ± 0.0020 (n=5) | 0.4774 ± 0.0634 (n=5) | 0.6194 ± 0.0656 (n=5) | 0.6426 ± 0.0486 (n=5) | 0.2857 ± 0.2068 (n=5) | 0.2589 ± 0.2574 (n=5) |
| Train Ticket | Decision-level | 0.9813 ± 0.0015 (n=5) | 0.4849 ± 0.0576 (n=5) | 0.5681 ± 0.0477 (n=5) | 0.6207 ± 0.0496 (n=5) | 0.0778 ± 0.0909 (n=5) | 0.0587 ± 0.1165 (n=5) |
| LO2v2 itself (reference) | AMSFuse (cross-modal attention) | 0.9929 (n=1) | 0.7204 (n=1) |  |  |  |  |


## Control – placebo check for time drift

| system | splits | test AUROC | test AUPRC | guessing |
|---|---|---|---|---|
| Online Boutique | 5 | 0.5582 ± 0.0486 (n=5) | 0.5723 ± 0.0504 (n=5) | AUROC 0.5, AUPRC 0.5 |
| Train Ticket | 5 | 0.6579 ± 0.0507 (n=5) | 0.6867 ± 0.0613 (n=5) | AUROC 0.5, AUPRC 0.5 |


## Inference time and size

| method | runs | ms per window (mean) | parameters |
|---|---|---|---|
| AMSFuse (cross-modal attention) | 15 | 5.29 | 284801 |
| Concatenation | 15 | 4.51 | 259585 |
| Decision-level | 15 | 4.96 | 259846 |
| Gated | 15 | 4.71 | 288193 |
