# Project 3 report

**UCLA ECE 201C · Block Diffusion LLM · Updated 2026-11-30**

Rapid-LLM models block diffusion for dense single-GPU inference. For Llama-3.1-8B on one A100,
the supplementary batch sweep brackets the modeled decode crossover for `(b,R)=(8,4)`
between 24 and 32 sequences. A schedule sweep extends the comparison to all nine
slide-suggested pairs with `R<b`. At batch 16 and an 8,192-token prompt, the `(8,4)`
schedule has a 1.22× decode speedup and a 1.04× end-to-end speedup. The published-data
comparisons quantify timing error and a diffusion memory-capacity miss.
[Published-data comparisons](#published-data-comparisons)

[Project specification](PROJECT_SPEC.md) · [Milestones and development log](PROJECT_PLAN.md) · [Frozen AR baseline](baselines/project3_ar.json)

## Objective and comparison

The project asks when processing a block of output positions together reduces latency and where repeated refinement starts to dominate. The fixed comparison uses the course's dense Llama-3.1-8B shape on one A100 80 GB, BF16, with a 512-token prompt per sequence. It pairs AR and diffusion for batch sizes 1, 16, and 64 and output lengths 128 and 256. The recorded diffusion runs use block width 8, four refinement calls, and one separate K/V commit per block. All times describe the analytical simulator's predicted GPU workload. Course assignment, p. 1 · Options deck, slides 16–22

## What was implemented

1. **Opt-in configuration.** A top-level `project_param.block_diffusion` in the model YAML specifies `block_size`, `refine_rounds`, and `separate_commit_pass`. The stock input and feature-off path retain their AR behavior. The supported diffusion scope is dense MHA or GQA on one GPU with the analytical backend. [config.py](config.py) · [Runnable diffusion YAML](configs/model-config/course_project/Llama3.1-8B_block_diffusion.yaml)
2. **One wider decode call.** A call processes `B*q` active rows in the projections, feed-forward layers, and LM head. A GQA group handles `q*g` query rows against its own K/V operand, where `g` is the number of query heads sharing a KV head. Attention covers the committed prefix plus the active block. The existing GEMM and pointwise timing machinery prices that work. [llm_util.py](llm_util.py) · [inference_timing.py](inference_timing.py)
3. **Block schedule and cache commit.** The scheduler prices a representative refinement at each block's actual width and context, then sums the cost of all modeled calls. Each block contributes its emitted positions to the prefix once. With a separate commit, the simulator prices an additional transformer pass with the output head omitted, including for the last block. With `separate_commit_pass: false`, the model assumes the last refinement can commit without an extra forward. A partial final block uses its actual size. [simulate_inference_graph.py](simulate_inference_graph.py)
4. **Memory replay and metrics.** Normal and memory-only inference share the diffusion peak estimator. It reserves one reusable set of active-block KV slots alongside the committed prefix and accounts for transient buffers, including materialized attention scores and refinement logits. It replays the last block of each width and compares the decode peak with prefill. The CLI reports latency, calls, GEMM FLOPs, throughput, and peak memory. [inference_timing.py](inference_timing.py) · [memory_estimation.py](memory_estimation.py) · [run_perf.py](run_perf.py)

### Worked example

At batch 2, the first 8-position block after a 512-token prompt has 16 active projection rows and 520 visible keys. Llama has eight KV heads per sequence and four query heads per KV head. The QKV projection is `(16,4096,6144)` in `(M,K,N)` notation. The score GEMM is `(16,32,128,520)` in `(group,M,K,N)` notation because there are `2*8=16` independent KV groups with `8*4=32` query rows each. Score and value GEMMs together cost `4*2*32*8*520*128 = 136,314,880` FLOPs per layer and call. The ideal prefix read is 4 MiB per layer and call, with 64 KiB of active K/V slots for the block in that layer. After commit, the next block sees a 520-token prefix. [Shape and timing test](tests/test_block_diffusion.py) · [Definitions and formulas](PROJECT_SPEC.md#modeling-definitions)

For 128 output tokens, AR makes 128 decode calls. Diffusion makes 16 blocks × 5 calls = 80 decode calls, but processes 640 position-passes per sequence across those calls. The model charges a common prompt prefill in both modes.

At batch 2, one AR call projects two vocabulary rows. Its LM-head shape is
`(2, 4096, 128256)`, so the call contributes `2*2*4096*128256 = 2,101,346,304`
LM-head FLOPs. Each refinement of an 8-token block projects 16 vocabulary rows.
The separate commit runs the transformer and skips the vocabulary projection.
[AR FLOP regression test](tests/test_block_diffusion.py)

## Results from the fixed matrix

The original AR timings come from the frozen baseline at source commit `ce9bfe7`. The diffusion timings were first recorded from corresponding CLI runs. [reproduce.py](reproduce.py) now runs the paired matrix and generates these comparison metrics. Latency below uses seconds and preserves four decimals. Speedup is `AR decode time / diffusion decode time`.

| Batch | Output | Prefill, both (s) | AR decode (s) | Diffusion decode (s) | AR total (s) | Diffusion total (s) | Decode speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 0.0366 | 1.5496 | 0.9642 | 1.5862 | 1.0008 | 1.61× |
| 1 | 256 | 0.0366 | 3.1003 | 1.9294 | 3.1368 | 1.9660 | 1.61× |
| 16 | 128 | 0.4606 | 1.7306 | 1.2943 | 2.1912 | 1.7550 | 1.34× |
| 16 | 256 | 0.4606 | 3.4786 | 2.6051 | 3.9392 | 3.0657 | 1.34× |
| 64 | 128 | 1.8208 | 2.3098 | 3.3419 | 4.1307 | 5.1628 | 0.69× |
| 64 | 256 | 1.8208 | 4.6892 | 6.7493 | 6.5100 | 8.5702 | 0.69× |

Aggregate throughput is `B*O/T_decode` in output tokens per second. The per-sequence rate, `O/T_decode`, is in each run's `timing.decode_tokens_per_s.overall` in `results.json`. Decode and overall peaks are per GPU. Decode calls are for the synchronous batch. Prefill contributes one additional pass in every row.

| Batch | Output | Decode calls AR / diffusion | Throughput AR / diffusion (tok/s) | Decode peak AR / diffusion (GiB) | Overall peak, both (GiB) | Decode GEMM work AR / diffusion (TFLOP) | FLOP ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 128 / 80 | 82.60 / 132.75 | 15.04 / 15.04 | 15.14 | 1.96 / 9.67 | 4.93× |
| 1 | 256 | 256 / 160 | 82.57 / 132.68 | 15.05 / 15.05 | 15.14 | 3.93 / 19.38 | 4.93× |
| 16 | 128 | 128 / 80 | 1183.41 / 1582.26 | 16.21 / 16.24 | 17.91 | 31.36 / 154.66 | 4.93× |
| 16 | 256 | 256 / 160 | 1177.50 / 1572.32 | 16.46 / 16.49 | 17.91 | 62.85 / 310.00 | 4.93× |
| 64 | 128 | 128 / 80 | 3546.58 / 2451.27 | 19.97 / 20.08 | 26.79 | 125.43 / 618.63 | 4.93× |
| 64 | 256 | 256 / 160 | 3494.02 / 2427.50 | 20.97 / 21.08 | 26.79 | 251.41 / 1240.01 | 4.93× |

The FLOP columns sum batch decode GEMMs with `2*M*K*N` operations per GEMM and per independent instance of a batched GEMM. AR sums each step at its actual key length and counts all `B` LM-head rows. Diffusion counts the transformer on every pass and the LM head on each refinement. The FLOP ratio is diffusion divided by AR. AR latency still uses the frozen timing path with the legacy one-row LM-head descriptor. [FLOP definitions](PROJECT_SPEC.md#operator-shapes-and-arithmetic) · [AR data and provenance](baselines/project3_ar.json)

### Interpretation

- **GEMM work and latency tell different parts of the story.** Diffusion performs 4.93× as many GEMM FLOPs in all six fixed pairs. Both counts scale linearly with batch at a fixed sequence length. At batch 1 with 128 output tokens, diffusion reduces decode calls from 128 to 80 and runs 1.61× faster in the model. Fewer calls can reduce repeated weight and prefix reads. At batch 64, AR already shares weights across more sequences and the modeled diffusion speedup falls to 0.69×. A per-operator timing breakdown could quantify the contribution of each mechanism.
- **Prefill sets overall peak memory in all six pairs.** Diffusion adds decode scratch, visible at batch 64, but both modes retain the same final KV length. At batch 64 with 256 output tokens, final KV occupies 6 GiB before weights and temporaries. The overall peak is 26.79 GiB in both modes and all six configurations fit.
- **First output arrives in larger units.** With 128 output tokens at batch 1, modeled time to first output is about 0.049 s for stock AR and 0.097 s for diffusion. The latter includes all four first-block refinements and the commit, while overall decode throughput is higher in that case.

## Verification and open questions

- All seven frozen AR cases matched on rerun, including full-precision metrics and standard report hashes. The frozen cases cover the six paired workloads and the original 1,024-prompt/1,024-output smoke run. AR retains stock first/last-step sampling. Diffusion sums the modeled block times directly. [Baseline checker](baselines/check_project3_ar.py)
- The November 26 one-shot rerun completed 26 simulations. Independent arithmetic matched both modes' exact GEMM totals in all 13 pairs. Every existing JSON field and all 81 other archived files matched the previous full run, including both figures. The six fixed AR timing and memory records also matched the frozen values exactly. [One-shot script](reproduce.py) · [Run record](PROJECT_PLAN.md#development-log)
- The November 28 isolated suite passed **47 tests** with two skips because AstraSim ET conversion was unavailable. Project tests cover exact AR step sampling, AR GEMM accounting, the wider GQA shapes, both commit conventions, exact block timings with a short tail, zero output, the neutral `b=1,R=1` path, and memory-only versus timed replay. Separate CLI checks exercised memory-only mode, an empty prompt, and the 64-call no-extra-pass case. [Tests](tests/test_block_diffusion.py) · [Development log](PROJECT_PLAN.md#development-log)
- **One-position refinement.** A timing probe at `q=1` matched the AR transformer-layer time exactly at batches 1, 16, and 64. The output projection plus vocabulary softmax also matched at batch 1. The diffusion output head took 1.86 µs more at batch 16 and 7.82 µs more at batch 64 for this call. The stock AR GEMM prices a one-row projection and its vocabulary softmax uses all `B` rows. Diffusion prices the GEMM over `B*q` rows. The aggregate effect on the fixed-matrix speedups remains open. [Head timing path](train_timing.py) · [Decode timing path](inference_timing.py)

The probe called `TimeCalculationLLMInference._build_decode_transformer_results` with
`query_tokens=1`, `total_seq_len=513`, `use_moe_layer=False`, and the output head enabled.
It used the stock Llama and A100 configs, a 512-token prompt, and one output token. The diffusion
config set `b=1,R=1,separate_commit_pass=true` to keep the block path active while timing its
refinement alone. The schedule-level test separately verifies exact parity for the one-pass
`b=1,R=1` configuration, which dispatches to stock AR.

### How the KV commit is counted

A refinement forward computes layer K/V from the current block it receives, then produces logits used to update that block. The finalized tokens after the last update can differ from the tokens that went into that forward. Within-block attention can also change the hidden states of positions whose own token stayed the same. A separate forward takes the finalized block as input and writes the committed K/V so the next block can attend to it. The model prices that transformer work with the output head omitted.

The assignment handout names the `R` refinement calls and summarizes what happens when the block joins the context. Kickoff slide 35 supplies the final step explicitly, and Options slides 16–21 give the same sequence. The fixed evaluation therefore uses `R+1` calls per block. At `b=8,R=4`, the one-shot script counts 80 calls for 128 output tokens and 160 for 256. The simulator also supports an idealized within-budget commit for a separate sensitivity study. Assignment handout, p. 1 · Options deck, slides 16–21 · Kickoff, slide 35

## Supplementary A100 studies

Both studies use the same BF16 Llama-3.1-8B and A100 inputs as the fixed evaluation, with
128 output tokens per sequence, 8 positions per block, four refinements, and one commit.
The batch study fixes the prompt at 512 tokens and uses batches 1, 16, 24, 32, 48, and 64.
The prompt study uses 512, 2,048, and 8,192 tokens at batches 1 and 16. Every pair therefore
has 128 AR decode calls and 80 diffusion decode calls. Latency and throughput comparisons
use the stock AR reference, including its legacy output-head timing.

### Batch crossover

The sampled decode crossover is between batches 24 and 32. At batch 24, AR takes
1.8271 s to decode and diffusion takes 1.5326 s, a 1.19× speedup. At batch 32,
AR takes 1.9237 s and diffusion takes 2.0141 s, a 0.96× speedup. The ordering is
consistent with AR sharing the projection weights across more sequences as batch increases, while diffusion
repeatedly computes all eight active positions per sequence. The plotted line connects
sampled points, and the data bracket the crossover. See `plots/batch_crossover.png`
for speedup and aggregate decode throughput.

### Prompt length and KV traffic

At batch 1, decode speedup changes from 1.61× at 512 prompt tokens to 1.57× at 8,192,
and total speedup falls from 1.58× to 1.35×. At batch 16, decode speedup drops from
1.34× to 1.22×, while total speedup drops from 1.25× to 1.04×. At the longest prompt,
both modes spend 10.6443 s in prefill. Diffusion reduces decode from 2.7729 s to 2.2762 s
and total latency from 13.4172 s to 12.9205 s.

Prefill sets overall peak memory for all the supplementary pairs. The largest case
uses 62.27 GiB overall in both modes, with 17.73 GiB of modeled headroom. Its decode
peak is 31.21 GiB for AR and 31.27 GiB for diffusion. See `plots/prompt_length.png`
for the speedup and memory curves.

At batch 16 and an 8,192-token prompt, AR uses 39.60 TFLOP of decode GEMM work
and diffusion uses 195.89 TFLOP. The ratio rises from 4.93× at a 512-token prompt
to 4.95× at 8,192. Attention accounts for a larger share of work at longer prompts,
and diffusion performs five transformer position-passes per emitted token versus
one in AR.

As a concrete example, at batch 16 and prompt 8,192, one diffusion call projects
`B*q = 16*8 = 128` rows with shared weights. At the start, each GQA group has 32 query rows
and sees 8,200 keys. The corresponding first AR call projects 16 rows, has four query rows
per group, and sees 8,193 keys. Both modes have 16 GiB of committed KV to read at the start
of decode, while AR and diffusion finish with 16.25 GiB of resident KV. Summed over decode,
exact logical committed-prefix reads are 2,063.875 GiB for AR and 1,289.375 GiB for
diffusion. These totals multiply each pass's prefix length by 2 MiB per batch token across
layers. Tiled HBM traffic can differ because the model prices reuse and scratch traffic
separately. [KV and capacity formulas](PROJECT_SPEC.md#kv-traffic-capacity-and-hardware)

### Block size and refinement count

The schedule sweep keeps the prompt at 512 tokens and output at 128 tokens on the
course A100. It runs all nine `(b,R)` pairs from `b ∈ {4,8,16,32}` and
`R ∈ {2,4,8}` with `R<b`, at batches 1, 8, 16, 24, 32, 48, and 64. Each
diffusion block adds one separate commit pass. The matching stock AR control is
shared across schedules for each batch. The throughput plot uses emitted output
tokens per second across the batch, with decode seconds as the denominator. The
memory plots show the decode peak and the maximum over prefill and decode in GiB.

At batch 16, doubling block width from 8 to 16 with four refinements reduces the
call count from `16*5=80` to `8*5=40`. The first projection grows from 128 to 256
active rows. A GQA group grows from 32 to 64 query rows and sees 520 versus 528 keys.
The wider call can reuse its weights and prefix K/V across more rows. The total
transformer position-passes per sequence stay at 640 in both schedules, while the
larger rectangular attention adds work and score scratch. At fixed block width,
increasing `R` adds another full refinement per round and reuses the same buffers.

**Width and refinement both change the crossover.** Seven schedules have a sampled
AR catch-up bracket. At width 16, the two-refinement schedule stays ahead at every
sampled batch. The bracket is 32–48 with four refinements and 16–24 with eight.
Width 8 with two refinements also stays ahead through batch 64. The earliest
bracket is 8–16 for width 32 with eight refinements. These intervals are between
sampled batches at the fixed prompt and output lengths. [Crossover heatmap](docs/case_studies/schedule/plots/schedule_crossovers.png)

**The fastest tested schedule depends on batch.** At batch 1, `(32,2)` decodes in
0.1586 s versus AR's 1.5496 s, a 9.77× modeled speedup. At batch 64, `(16,2)`
decodes in 1.6543 s versus AR's 2.3098 s, a 1.40× modeled speedup. At batch 16 with
four refinements, widening the block from 8 to 16 to 32 cuts the call count from
80 to 40 to 20, and decode time goes from 1.2943 s to 0.9518 s to 1.0905 s. The
cost of a wider forward matters alongside how often it runs. These schedules were
evaluated for timing and memory. Output quality across refinement budgets remains
unmeasured. The comparison uses the stock AR timing, including the legacy output-head
descriptor. [Latency, throughput, and memory figure](docs/case_studies/schedule/plots/schedule_metrics.png)

**Width raises the decode peak.** At batch 64, the AR decode peak is 19.97 GiB
and the largest diffusion decode peak is 20.45 GiB with width 32, an increase of
0.47 GiB using full-precision values. The number of refinements leaves the peak
unchanged at a given width and batch because the buffers are reused. Shared prefill
sets the overall peak in all 63 comparisons, and the highest overall peak is 26.79 GiB.
All 70 simulations fit. [Paired rows and crossover brackets](docs/case_studies/schedule/summary.md)

## Reproduction

Use the course's Python 3.12 setup and pinned [dependencies](requirements.txt). From the repository root, run the one-shot evaluation with the activated environment.

```bash
python reproduce.py
```

The script writes a timestamped directory under `output/project3_evaluation/`. The
fixed, batch, and prompt studies share 13 distinct AR/diffusion pairs. The schedule
sweep adds 58 simulations, reusing the overlapping AR controls and `(8,4)` cases.
`summary.md` links the paired tables to the four course plots and the 16 published-data
comparisons under `published/`. `results.json` records the
full-precision metrics, including each mode's exact integer `decode_gemm_flops`.
The archive retains model YAMLs, logs, and memory reports. Run
`python reproduce.py --fixed-only` for the six required pairs or
`python reproduce.py --schedule-only` for just the new schedule sweep. All diffusion
studies use a separate KV commit.

The recorded fixed, batch, and prompt run used `python -X utf8 -B reproduce.py`
with Python 3.12.10 before the schedule study was added.
Its local archive is `output/project3_evaluation/20261126T202007955075Z/`.
[Paired tables](docs/case_studies/summary.md) · [Archived results](docs/case_studies/results.json)

The recorded schedule run used `python -X utf8 -B reproduce.py --schedule-only --jobs 6`
with Python 3.12.10. Its archive contains 63 diffusion simulations and seven shared AR
controls. Independent checks matched all call counts, exact GEMM FLOPs, diffusion prefix
reads and final KV bytes, throughput, peak-memory accounting, and crossover decisions.
The overlapping AR and `(8,4)` diffusion records matched the previous archive at full
precision. [Schedule tables](docs/case_studies/schedule/summary.md) · [Exact schedule results](docs/case_studies/schedule/results.json)

A separate `python -X utf8 -B reproduce.py --fixed-only` rerun matched all six earlier
paired records exactly.

The baseline checker independently checks all seven AR references, including the smoke run. Use the following PowerShell commands to run the checker and a single diffusion case by hand.

```powershell
& .venv/Scripts/python.exe -X utf8 -B baselines/check_project3_ar.py

$repo = (Get-Location).Path
$runDir = Join-Path ([IO.Path]::GetTempPath()) ('rapid-project3-report-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $runDir | Out-Null
Push-Location $runDir
try {
    & "$repo/.venv/Scripts/python.exe" -X utf8 -B "$repo/run_perf.py" `
        --hardware_config "$repo/configs/hardware-config/course_project/a100_80GB_1gpu.yaml" `
        --model_config "$repo/configs/model-config/course_project/Llama3.1-8B_block_diffusion.yaml"
} finally {
    Pop-Location
}
$runDir
```

The manual diffusion command reproduces the `B=1,O=128` row. The CLI writes `output/LLM/LLM_inference_results.txt` and `output/LLM/memory-summary/memory_capacity_comparison.txt`. [Setup and run instructions](README.md#reproduce-the-project-3-evaluation) · Submission instructions

<a id="published-measurements-review"></a>

## Published-data comparisons

The A100 model predicts the direction of the diffusion speedup from fewer refinements. Its absolute throughput is optimistic in all four published cases. Two independent benchmarks test the cached AR control, and a separate measured out-of-memory boundary tests the diffusion capacity model.

![Four comparisons of Rapid-LLM with published measurements](docs/published_comparisons.png)

Run `python compare_published.py` from the repository root for these 16 workloads, or `python reproduce.py` for the complete suite. Each validation run saves the hardware and model YAMLs, logs, full-precision `results.json`, presentation figure and `tables.md`. The AR latency records include all 30 measured-position predictions. The comparisons were run locally with Python 3.12.2. The simulator uses the course BF16 single-A100 configuration throughout. The error percentages below use the published value as the denominator. [Runner](compare_published.py) · [Reproduction instructions](README.md#reproduce-the-project-3-evaluation)

### Block-diffusion measurements

**Closest workload and refinement-count match.** Kim et al. Figure 5, upper-right panel,
reports LLaDA-8B-Instruct with Fast-dLLM DualCache at a 512-token prompt, 128-token output,
and 32-token blocks. Four blocks divide the paper's total denoising budget `K=16` or `32`
into `R=4` or `8` refinements per block. The related batch study in §3.5 explicitly uses a
single A100 80 GB. Appendix C extends that study and does not specify the GPU or timed region
separately. The paper's general experimental setup specifies FP16. [Figure 5 and Appendix C](https://arxiv.org/html/2510.04146v2#A3) · [Batch study and GPU](https://arxiv.org/html/2510.04146v2#S3.SS5) · [General setup](https://arxiv.org/html/2510.04146v2#S3.SS1)

The simulator rerun uses the course A100 BF16 config and the LLaDA checkpoint dimensions:
32 layers, width 4,096, 32 query and KV heads, FFN width 12,288, and vocabulary 126,464.
It models a committed-prefix cache and one extra transformer pass per block to save KV, with the LM head omitted. The published
implementation uses approximate cache reuse on both sides of the active block, including
masked suffix positions. At batch 16 each simulated refinement projects `16*32=512` rows,
and first-block attention sees `512+32=544` keys per head. The four separate commits give
`4*(4+1)=20` or `4*(8+1)=36` total decode forwards. [LLaDA model config](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct/blob/main/config.json) · [Fast-dLLM DualCache](https://arxiv.org/html/2505.22618v1)

All rates below are aggregate output tokens/s. Published values are approximate chart reads,
rounded to the nearest 5 tokens/s. Simulator rates divide `B*128` by decode or total seconds.

| Batch | Refinements/block | Published Figure 5 | Simulated decode | Simulated prefill + decode |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | ≈170 | 512.13 | 446.33 |
| 1 | 8 | ≈90 | 283.41 | 262.03 |
| 16 | 4 | ≈380 | 2,430.32 | 1,573.99 |
| 16 | 8 | ≈265 | 1,344.22 | 1,033.29 |

Reducing the refinement count from eight to four raises throughput by about 1.9× and 1.4×
in the measurements at batches 1 and 16. Rapid-LLM predicts 1.81× decode at both batches and
1.70× and 1.52× with prefill included. Both simulated timing boundaries yield higher
absolute rates. The different cache protocol, GPU kernel and runtime overheads, and uncertain
measurement boundary limit this to a comparison of trends and observed gaps.
[Published figure](https://arxiv.org/html/2510.04146v2#A3.F5) · [Reproduction runner](compare_published.py)

The new run reproduced all four earlier rates to the precision shown. For example, at batch 16 and four refinements, the simulator emits 2,048 tokens in 1.30 seconds including prefill, about 1,574 tok/s. The figure reads approximately 380 tok/s. Across the four settings, the simulated rates including prefill span **2.6–4.1 times** the published rates. The paper’s exact timed region is unspecified. This limits attribution of the discrepancy to a particular operation. [Kim et al., Fig. 5](https://arxiv.org/pdf/2510.04146v2#page=11)

**Diffusion capacity at the observed failure boundary.** Figure 4b explicitly identifies the A100 and marks an out-of-memory failure at batch 32. We reproduced the long-prompt setting with 2,048 input tokens, 128 output tokens, 32-token blocks and 128 denoising steps, or 32 refinements per block. The four additional modeled commit passes implement the course convention. [Kim et al., §3.5 and Fig. 4b](https://arxiv.org/pdf/2510.04146v2#page=6)

| Batch | Published A100 outcome | Rapid-LLM peak (GiB) | Modeled headroom (GiB) | Modeled outcome |
| ---: | --- | ---: | ---: | --- |
| 16 | Fits | 38.65 | 41.35 | Fits |
| 32 | Out of memory | 62.37 | 17.63 | Fits |

At batch 32, prefill sets the modeled peak. Decode peaks at 49.17 GiB. Even reserving KV for all 128 output positions at once would add at most 2 GiB relative to an empty output cache: `32 sequences × 128 positions × 32 layers × 2 (K,V) × 32 heads × 128 elements × 2 bytes`. Suffix KV alone cannot explain 17.63 GiB of headroom. The paper reports the failure outcome without a peak allocation or operator-level memory trace. DualCache refresh workspaces, attention implementation and allocator reservations remain possible contributors.

**Closest native block width.** Optimus Figures 1 and 3 characterize dense SDAR-8B with
native 8-token blocks on an A100 80 GB. Figure 1 annotates about 2.5 tokens/step for BD8,
and the course schedule emits `8/5=1.6` tokens per forward per sequence including the
commit. Use these as schedule context since the paper does not specify which forwards enter
that annotation. The main evaluation uses FP16 and confidence-based token selection.
For throughput, §7.3 and Figure 8 explicitly exclude prefill and use ShareGPT, whose requests
average 213 input and 321 output tokens. Figure 8's Chunk 8 is an execution chunk in a native
32-token model. Its LMDeploy-BD32 curve is the standard fixed-block baseline.
[Figures 1 and 3](https://arxiv.org/html/2605.24832v1#S1.F1) · [Experiment setup](https://arxiv.org/html/2605.24832v1#S7.SS1) · [Decode-throughput measurement](https://arxiv.org/html/2605.24832v1#S7.SS3)

**Published serving numbers.** FOCUS Figure 6 labels the standard SDAR-8B-Chat LMDeploy
diffusion baseline at 838 and 913 output tokens/s at batch sizes 32 and 64 on one
A100-SXM4-80GB. This is ShareGPT end-to-end throughput with 32-token blocks, continuous
batching, and an output cap of 2,048. The corresponding course sweep at 512 input and 128
output tokens grows from 1,399 to 1,587 output tokens/s with prefill included. The published
increase is about 9%, compared with about 13% in Rapid-LLM, under different block, workload,
and scheduling conditions. [FOCUS Figure 6 and §5.3](https://mcanini.github.io/papers/focus.icml26.pdf#page=7) · [Rapid-LLM sweep](docs/case_studies/summary.md)

### Cached AR decode latency

Chen's Table 9 times BF16 Llama-3.1-8B-Instruct with PyTorch SDPA on one A100-SXM4-80GB at batch 1. We priced the same 35 single-token positions and took the median of steps 6 through 35, after five warmup positions. For a prompt of 2,048, the first measured step sees 2,054 keys and the last sees 2,083. Each simulated step was priced individually. The comparison excludes prefill and uses the published wall times without a calibration factor. [Chen, §3.1 and Table 9](https://arxiv.org/html/2605.30571v1#A2)

| Prompt tokens | Published ms/token | Rapid-LLM ms/token | Signed error |
| ---: | ---: | ---: | ---: |
| 2,048 | 19.32 | 12.21 | −36.8% |
| 4,096 | 22.54 | 12.34 | −45.2% |
| 8,192 | 29.02 | 12.61 | −56.5% |
| 16,384 | 41.54 | 13.16 | −68.3% |

Increasing context eightfold raises measured step latency **2.15×** and simulated latency **1.08×**. A constant time offset would still miss the context dependence. The measurements include the PyTorch execution path. The simulator prices an analytical operator graph. These four cells establish the size and direction of the gap but cannot isolate its cause.

### Cached AR memory

Nie et al. report Llama 3 8B Base with KV caching, BF16, batch 1 on a single A100-80GB. We used the course Llama 3.1 8B shape and matched all six input/output length pairs. The simulator reports the larger of prefill and decode peak in GiB. The paper labels its memory values “GB” and leaves the byte divisor and allocator statistic unspecified. The table interprets GB as decimal and converts simulator GiB by multiplying by `2^30 / 10^9`. [Nie et al., Appendix B.7, Table 11](https://arxiv.org/pdf/2502.09992#page=27)

| Prompt | Output | Published GB | Rapid-LLM decimal GB | Signed error |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 512 | 16.32 | 16.26 | −0.4% |
| 512 | 1,024 | 16.43 | 16.26 | −1.0% |
| 512 | 2,048 | 16.73 | 16.40 | −2.0% |
| 1,024 | 512 | 16.36 | 16.46 | +0.6% |
| 1,024 | 1,024 | 16.41 | 16.46 | +0.3% |
| 1,024 | 2,048 | 16.74 | 16.46 | −1.7% |

The nominal footprint matches within 2.0% under this unit convention. If the authors used GB to mean GiB, the simulator comes in 6.3–8.7% low. At a 512-token prompt, extending output from 512 to 2,048 raises the reported footprint by 0.41 GB and the modeled peak by 0.14 GB. Agreement on the total therefore provides limited evidence about incremental KV or workspace allocation.

## Remaining work

The reproducible comparisons cover the published-data requirement. A controlled absolute latency measurement for the native eight-token diffusion schedule with matching cache behavior remains open. The README procedure reproduced the archived results from a fresh public fork clone. [Project checklist](PROJECT_PLAN.md#5-reproduce-and-package-the-submission)
