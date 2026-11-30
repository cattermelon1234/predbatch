# PredBatch comparison

CPU simulation; times depend on the configured execution-cost model.

| Policy | Cache | Requests/s | Output tokens/s | Goodput/s | E2E p95 (s) | TTFT p95 (s) | Unfinished |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fcfs | False | 61.4290 | 4616.3923 | 33.1717 | 1.6940 | 1.5891 | 0 |
| fcfs | True | 71.8953 | 5402.9330 | 71.8953 | 1.0165 | 0.9046 | 0 |
| round-robin | False | 61.5046 | 4622.0709 | 33.6225 | 1.7132 | 1.5861 | 0 |
| round-robin | True | 68.3634 | 5137.5130 | 66.3125 | 1.0100 | 0.8573 | 0 |
| las | False | 61.4290 | 4616.3923 | 33.1717 | 1.6940 | 1.5891 | 0 |
| las | True | 71.8953 | 5402.9330 | 71.8953 | 1.0165 | 0.9046 | 0 |
| oracle-srtf | False | 60.6344 | 4556.6777 | 54.1668 | 2.5516 | 2.2324 | 0 |
| oracle-srtf | True | 70.0259 | 5262.4438 | 64.8906 | 1.3947 | 1.0826 | 0 |

See each run's summary.json for timing assumptions, SLOs, window definitions, length buckets, cache statistics, and input hashes.
