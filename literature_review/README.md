# Literature review – search and screening record

Thesis Section 2.2 (review method) and Figure 2.1 (literature search and screening flow).

| File | What it holds |
|---|---|
| `search_log.xlsx` | Every search: source, exact search string, field, filters, date and number of hits (sheet *Search log*), hits by search group, the screening counts behind Figure 2.1, and the exclusion reasons at each stage |
| `screening_results.xlsx` | The inclusion criteria (I1–I7) and exclusion criteria (E1–E7), a summary by search, the 162 included records, and all 2,689 screened records with their decision and criterion code |
| `arxiv_export.py` | Runs the three arXiv searches (A-ARX, B1-ARX, B2-ARX) through the official arXiv API and writes RIS files for Mendeley and CSV files for screening |

## How the review was done

- **Sources:** IEEE Xplore, ACM Digital Library, ScienceDirect, SpringerLink and arXiv.
- **Group A, systematic search:** system terms (microservice, cloud service, online service system)
  AND task terms (anomaly detection, failure detection, root cause analysis) AND data terms (logs,
  metrics, traces, multimodal), in abstracts, 2017 to 2026. 1,993 records.
- **Group B, targeted search on methods:** fusion for telemetry, and missing modalities. 688 records.
- **Group C, targeted search on evaluation practice:** precision-recall under imbalance, leakage and
  statistical comparison of classifiers. 8 records.
- **Screening:** duplicates removed by DOI and then by title, then title and abstract screening against the
  criteria (SpringerLink exports have no abstracts, so those records were screened on title), then full text
  for records that stayed uncertain.
- **Result:** 131 studies from the systematic search and 31 from the targeted searches, 162 in total.

To repeat the arXiv searches:

```
python arxiv_export.py --out-dir arxiv_export_out
```

It needs only the Python standard library and internet access. arXiv adds new papers over time, so the
counts of a new run can be higher than those in the search log.
