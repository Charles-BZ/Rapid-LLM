# Project 3 evaluation

## Fixed evaluation

Llama-3.1-8B on one A100 80 GB, BF16.
Diffusion uses block size 8 and 4 refinements.
Separate KV commit pass: True.
Paired entries read AR / diffusion. Calls and throughput cover decode. Peak memory is over prefill and decode.
GEMM work covers one full batch of decode and excludes prefill and pointwise operations.
The AR FLOP count includes all vocabulary projection rows. AR latency uses the stock timing path.

| Batch | Prompt | Output | Prefill (s) | Decode (s) | Total (s) | Decode speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 128 | 0.0366 / 0.0366 | 1.5496 / 0.9642 | 1.5862 / 1.0008 | 1.61x |
| 1 | 512 | 256 | 0.0366 / 0.0366 | 3.1003 / 1.9294 | 3.1368 / 1.9660 | 1.61x |
| 16 | 512 | 128 | 0.4606 / 0.4606 | 1.7306 / 1.2943 | 2.1912 / 1.7550 | 1.34x |
| 16 | 512 | 256 | 0.4606 / 0.4606 | 3.4786 / 2.6051 | 3.9392 / 3.0657 | 1.34x |
| 64 | 512 | 128 | 1.8208 / 1.8208 | 2.3098 / 3.3419 | 4.1307 / 5.1628 | 0.69x |
| 64 | 512 | 256 | 1.8208 / 1.8208 | 4.6892 / 6.7493 | 6.5100 / 8.5702 | 0.69x |

| Batch | Output | Decode calls | Output tok/s | Peak per GPU (GiB) | Decode GEMM work (TFLOP) | FLOP ratio (diffusion / AR) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 128 / 80 | 82.60 / 132.75 | 15.14 / 15.14 | 1.96 / 9.67 | 4.93x |
| 1 | 256 | 256 / 160 | 82.57 / 132.68 | 15.14 / 15.14 | 3.93 / 19.38 | 4.93x |
| 16 | 128 | 128 / 80 | 1183.41 / 1582.26 | 17.91 / 17.91 | 31.36 / 154.66 | 4.93x |
| 16 | 256 | 256 / 160 | 1177.50 / 1572.32 | 17.91 / 17.91 | 62.85 / 310.00 | 4.93x |
| 64 | 128 | 128 / 80 | 3546.58 / 2451.27 | 26.79 / 26.79 | 125.43 / 618.63 | 4.93x |
| 64 | 256 | 256 / 160 | 3494.02 / 2427.50 | 26.79 / 26.79 | 251.41 / 1240.01 | 4.93x |

All supplementary pairs use 128 output tokens per sequence.

## Batch crossover

Paired entries read AR / diffusion. Speedup is AR time divided by diffusion time.

| Batch | Prompt | Prefill (s) | Decode (s) | Total (s) | Decode speedup | Decode tok/s | Decode peak (GiB) | Overall peak (GiB) | Decode GEMM work (TFLOP) | FLOP ratio (diffusion / AR) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 0.0366 / 0.0366 | 1.5496 / 0.9642 | 1.5862 / 1.0008 | 1.61x | 82.60 / 132.75 | 15.04 / 15.04 | 15.14 / 15.14 | 1.96 / 9.67 | 4.93x |
| 16 | 512 | 0.4606 / 0.4606 | 1.7306 / 1.2943 | 2.1912 / 1.7550 | 1.34x | 1183.41 / 1582.26 | 16.21 / 16.24 | 17.91 / 17.91 | 31.36 / 154.66 | 4.93x |
| 24 | 512 | 0.6885 / 0.6885 | 1.8271 / 1.5326 | 2.5156 / 2.2211 | 1.19x | 1681.32 / 2004.45 | 16.84 / 16.88 | 19.39 / 19.39 | 47.04 / 231.99 | 4.93x |
| 32 | 512 | 0.9134 / 0.9134 | 1.9237 / 2.0141 | 2.8371 / 2.9275 | 0.96x | 2129.26 / 2033.64 | 17.46 / 17.52 | 20.87 / 20.87 | 62.72 / 309.31 | 4.93x |
| 48 | 512 | 1.3698 / 1.3698 | 2.1168 / 2.5518 | 3.4866 / 3.9217 | 0.83x | 2902.56 / 2407.68 | 18.72 / 18.80 | 23.83 / 23.83 | 94.07 / 463.97 | 4.93x |
| 64 | 512 | 1.8208 / 1.8208 | 2.3098 / 3.3419 | 4.1307 / 5.1628 | 0.69x | 3546.58 / 2451.27 | 19.97 / 20.08 | 26.79 / 26.79 | 125.43 / 618.63 | 4.93x |

[Batch crossover figure](plots/batch_crossover.png)

## Prompt-length sweep

Paired entries read AR / diffusion. Speedup is AR time divided by diffusion time.

| Batch | Prompt | Prefill (s) | Decode (s) | Total (s) | Decode speedup | Decode tok/s | Decode peak (GiB) | Overall peak (GiB) | Decode GEMM work (TFLOP) | FLOP ratio (diffusion / AR) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 0.0366 / 0.0366 | 1.5496 / 0.9642 | 1.5862 / 1.0008 | 1.61x | 82.60 / 132.75 | 15.04 / 15.04 | 15.14 / 15.14 | 1.96 / 9.67 | 4.93x |
| 1 | 2048 | 0.1327 / 0.1327 | 1.5626 / 0.9765 | 1.6953 / 1.1092 | 1.60x | 81.91 / 131.08 | 15.22 / 15.22 | 15.70 / 15.70 | 2.06 / 10.18 | 4.94x |
| 1 | 8192 | 0.6720 / 0.6720 | 1.6147 / 1.0256 | 2.2868 / 1.6976 | 1.57x | 79.27 / 124.81 | 15.97 / 15.98 | 17.91 / 17.91 | 2.48 / 12.24 | 4.95x |
| 16 | 512 | 0.4606 / 0.4606 | 1.7306 / 1.2943 | 2.1912 / 1.7550 | 1.34x | 1183.41 / 1582.26 | 16.21 / 16.24 | 17.91 / 17.91 | 31.36 / 154.66 | 4.93x |
| 16 | 2048 | 1.9900 / 1.9900 | 1.9391 / 1.4907 | 3.9290 / 3.4807 | 1.30x | 1056.18 / 1373.83 | 19.21 / 19.24 | 26.79 / 26.79 | 33.01 / 162.90 | 4.94x |
| 16 | 8192 | 10.6443 / 10.6443 | 2.7729 / 2.2762 | 13.4172 / 12.9205 | 1.22x | 738.58 / 899.74 | 31.21 / 31.27 | 62.27 / 62.27 | 39.60 / 195.89 | 4.95x |

[Prompt-length figure](plots/prompt_length.png)

[Published-data comparisons](published/tables.md) · [Validation figure](published/published_comparisons.png)
