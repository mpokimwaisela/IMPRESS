# EMVP Benchmark Summary

## Headline Numbers

- CPU Answer share of online latency: 60.5-93.1%
- PIM Answer share of online latency: 55.8-89.2%
- CPU achieved Answer bandwidth: 19.72-22.08 GiB/s
- PIM achieved total Answer bandwidth: 26.23-31.00 GiB/s
- PIM achieved kernel-only bandwidth: 33.76-36.85 GiB/s
- Online speedup with PIM Answer (vs CPU Answer): 1.12-1.46x
- CPU scaling speedup: 3.33x
- PIM scaling speedup: 11.41x
- Missing PIM DB points: 25 GiB. These typically exceed MRAM capacity for the requested DPU count.

## Per-Size Table

| DB GiB | CPU Answer ms | PIM Answer ms | Online Speedup x | CPU Answer Share % | PIM Answer Share % | CPU BW GiB/s | PIM Total BW GiB/s | PIM Kernel BW GiB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 57.94 | 47.84 | 1.12 | 60.5 | 55.8 | 21.66 | 26.23 | 33.76 |
| 5 | 284.16 | 202.43 | 1.30 | 79.5 | 73.5 | 22.08 | 31.00 | 36.16 |
| 10 | 576.68 | 427.38 | 1.29 | 86.8 | 83.0 | 21.76 | 29.36 | 36.76 |
| 15 | 954.37 | 621.90 | 1.46 | 91.1 | 86.9 | 19.72 | 30.27 | 36.85 |
| 20 | 1145.23 | 829.20 | 1.34 | 92.0 | 89.2 | 21.91 | 30.27 | 36.76 |
| 25 | 1435.02 | n/a | n/a | 93.1 | n/a | 21.86 | n/a | n/a |
