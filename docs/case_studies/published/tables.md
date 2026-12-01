# Published-data comparisons

All simulator cases use the course A100.
Signed error is 100 × (simulated / published − 1).

## Chen · Table 9

Median single-token decode latency at batch 1.

| Prompt | Published ms | Modeled ms | Error |
| ---: | ---: | ---: | ---: |
| 2048 | 19.32 | 12.21 | -36.8% |
| 4096 | 22.54 | 12.34 | -45.2% |
| 8192 | 29.02 | 12.61 | -56.5% |
| 16384 | 41.54 | 13.16 | -68.3% |

## Kim et al. · Figure 5

Aggregate output tokens/s. Published chart readings are approximate.

| Batch | Refinements | Published | Modeled decode | Modeled with prefill |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | ≈170 | 512.1 | 446.3 |
| 1 | 8 | ≈90 | 283.4 | 262.0 |
| 16 | 4 | ≈380 | 2430.3 | 1574.0 |
| 16 | 8 | ≈265 | 1344.2 | 1033.3 |

## Kim et al. · Figure 4b

2,048-token prompt and 128 output tokens.

| Batch | Observed | Modeled | Modeled peak (GiB) |
| ---: | --- | --- | ---: |
| 16 | fits | fits | 38.65 |
| 32 | OOM | fits | 62.37 |

## Nie et al. · Table 11

Cached AR. Errors here treat the paper’s GB as decimal. The simulator records binary GiB.

| Prompt | Output | Published GB | Modeled GiB | Modeled GB | Error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 512 | 16.32 | 15.14 | 16.26 | -0.4% |
| 512 | 1024 | 16.43 | 15.14 | 16.26 | -1.0% |
| 512 | 2048 | 16.73 | 15.27 | 16.40 | -2.0% |
| 1024 | 512 | 16.36 | 15.33 | 16.46 | +0.6% |
| 1024 | 1024 | 16.41 | 15.33 | 16.46 | +0.3% |
| 1024 | 2048 | 16.74 | 15.33 | 16.46 | -1.7% |

Chen reports PyTorch SDPA wall time. Rapid-LLM prices analytical forward calls.
Kim uses FP16 DualCache. Rapid-LLM uses BF16 and caches the committed prefix.
Figure 5 leaves its timing boundary and device unspecified. Section 3.5 identifies the A100 for Figure 4.
Nie uses Llama 3 and labels memory as GB without a byte divisor or allocator metric. Rapid-LLM uses the Llama 3.1 shape.

[Chen, Table 9](https://arxiv.org/html/2605.30571v1#A2) · [Kim et al., Figures 4–5](https://arxiv.org/pdf/2510.04146v2) · [Nie et al., Table 11](https://arxiv.org/pdf/2502.09992#page=27)
