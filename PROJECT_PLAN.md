# Project 3 implementation plan

The block-diffusion model, seven-case AR regression, six-pair fixed evaluation, and supplementary A100 studies are implemented. The one-shot runner regenerates the batch, prompt-length, and schedule sweeps and the 16 published-data comparisons. A fresh clone of the public submission fork reproduced the archived results. [Reproduction runner](reproduce.py) · [Project report](project_report.md)

## Audit of the original course checkout

Reviewed all 81 PDF pages, the one-page submission DOCX, and the course READMEs and assignment file. The latency and memory traces below describe the starting point at `ce9bfe7`. See the milestone checklist and project report for the current paths and validation.

### From YAML to latency

| Stage | Verified behavior |
| --- | --- |
| Entry point | `run_perf.py` calls `run_LLM` to parse configs and run `validate_configs`, then `_run_llm_inference` to call `TimeCalculationLLMInference.calc_total_inference_time`. `ExecutionBackend.from_dict` defaults to analytical. The supplied hardware has one device and one replica. |
| Prefill | `inference_timing.py::calc_time` computes `S=seq_len-decode_len`, prices `S` query positions with `train_timing.py::compute_all_gemm_and_node_times` and `llm_util.py::process_gemm_shapes`, and builds a forward graph. On stock Llama, `flash_attention_kernel_forward` models causal prefill with tile skipping above the diagonal, staged KV loads, and a fused attention timing profile. Prefill is skipped for `S=0`. |
| AR schedule | `calc_decode_time` returns zero time and no samples for `O=0`. Otherwise `InferenceEngine._build_decode_graph` delegates to `DecodeGraph.build_decode_graph` in `simulate_inference_graph.py`. At zero-based token `j`, it sets `query_tokens=1` and the visible key length `S+j+1`. A sampled step creates a fresh timing object, prepares dense and optional MoE templates, and dispatches a forward graph. |
| Shapes | `llm_util.py::autoregressive_decoder_gemm` uses grouped-query attention: attention GEMMs retain the `(B*kv_heads, rows_per_group, K, N)` form. Ordinary GEMMs are flattened by `process_decode_gemm_shapes` and `reshape_gemm_to_3d`, which fold `B` into `M`. AR projects only one position per sequence. MLA has a separate latent-cache branch. |
| Operator pricing | `_build_decode_transformer_results` uses `train_timing.py::parallelism_gemm_forward`, `get_scale_softmax_f`, `get_residual_f`, `get_layernorm_f`, and activation and head helpers. GQA decode prices separate score, scale/softmax, and value operations, even for the stock FlashAttention-enabled model. `OperationTiming` and `DirectionTiming` store operation time, FLOPs, traffic where populated, and communication metadata. Decode embedding time in `node_breakdown` is zero. The timing table contains aggregate and component entries, so graph latency uses `transformer_time_f` and `linear_softmax_f`. |
| FLOPs and traffic | The single-GPU wrapper reports GEMM FLOPs as `2*batch*M*K*N`. Native tile timing uses `M*N*(2*K-1)`. `base_timing.py::get_gemm_time` enumerates tiled candidates with `tile.py::TiledGEMM`, prices register/L1/L2/DRAM traffic, adjusts for waves and launch overhead, and selects a candidate. `tile.py` estimates L2 tile reloads and approximate HBM cold/capacity misses and writes. The one-GPU attention wrapper times each KV-head group/request as a GEMM, multiplies the kernel body time by the group count, and adds one launch overhead per batched operation. Its returned traffic list stays empty. |
| Roofline | `TimeCalculation.roofline` picks a compute- or memory-bound term at each level by arithmetic intensity and takes the slowest level. It adds per-level access latency to the bandwidth term and uses effective throughput. `hw_component.py` instantiates the core and memory hierarchy from the hardware config. `extended_timing.py::ExtendedRooflineGemmBackend` is instantiated by default and can replace eligible GEMM latency using occupancy, waves, an overlapped timeline, and writes, while returning the native path's traffic estimate. Flash timing and unsupported shapes fall back to native timing. The extended path declines non-two-byte inputs and shapes with `min(M,N)<128`, so increased query width can switch timing regimes. |
| Graph execution | `train_timing.py::_prepare_execution_graphs` builds transformer templates and a pipeline graph in `simulate_train_graph.py`. `llm_execution.py::LLMExecutionDispatcher._run_pipeline_with_analytical_comm` converts communication sizes to times and calls `Graph.simulate`, an event scheduler driven by dependencies and device availability. The Project 3 single-device runs need no inter-device collectives. |
| AR aggregation | `sample_every=-1` is converted into an interval large enough to use first and last steps for course workloads. `_integrate_decode_samples` seeds the first sample and adds gap times times the mean endpoint latency and energy. This is the legacy approximation. The sample generator now deduplicates endpoints, including the first step at `sample_every=1`. Even with unique samples at every step, the current trapezoid weighting differs from summing discrete calls when times vary. `calc_total_inference_time` adds prefill, estimates TTFT and endpoint KV traffic, and computes AR token rates using sampled token indices. |

### From the graph to peak memory

- `inference_timing.py::calc_time` builds two memory snapshots. Prefill uses `seq_len=S` and `kv_cache_tokens=S`. Decode builds an independent graph at the final visible context `S+O` using `query_tokens=1`, then passes `seq_len=1`, its decode GEMM shapes, and `kv_cache_tokens=S+O` to `MemoryEstimator.build_memory_data`. The summary picks the maximum phase peak and warns above capacity, while timing continues.
- `memory_estimation.py::MemoryEstimator.build_memory_data` builds static weights from `llm_util.get_transformer_mem_layer`, adds embeddings/head according to the model settings, and uses `precision.kv_cache` and KV heads for persistent cache sizing. It builds per-operation temporary sizes from local shape outputs, including QKV, attention, FFN, and vocabulary logits. The estimator currently consults the global FlashAttention flag for score materialization, so stock Llama decode timing uses split attention while its memory estimate omits score scratch. Preserve the AR baseline and make the diffusion policy internally consistent.
- `MemoryEstimator.simulate_peak` requires a flattened graph from `LLMExecutionDispatcher.build_flattened_root_for_memory`. `simulate_train_graph.py::Graph.simulate_memory` seeds static bytes per device, adds and releases each modeled inference temporary around its node event, and takes the maximum recorded GiB across devices. This is an approximate liveness model. It does not simulate all allocator buffers in a production runtime. `kv_cache_bytes_by_layer` is an existing extension point and is unnecessary for identical dense layers.
- In the original checkout, `RAPID_MEM_ONLY=1` took a separate entry path through `memory_estimation.estimate_memory` to `llm_util.estimate_inference_memory` and used an AR-style decode snapshot. The current diffusion path shares the decode memory policy across both entry points, as verified in milestone 3.

### Original hooks and gaps

- H1 already exposed the top-level model YAML's `project_param` mapping. The implementation now validates `project_param.block_diffusion` through `config.py::resolve_block_diffusion`.
- H2 originally carried the query-width parameter through the decode path with one-token shapes. It now prices wider dense MHA/GQA calls, and `DecodeGraph._build_block_decode` schedules them and counts the passes. Normal and memory-only runs share block-aware decode memory replay.
- The kickoff schema and code map do not match this branch. `LLMInferenceConfig.from_dict` reads only `sample_every`; the slide 35 scheduler keys were ignored in a parse probe. The referenced `program/` modules, `course/regress.py`, `configs/projects/`, `configs/model-config/hf_to_config.py`, and README/debug example paths shown in outputs are absent. The stocked Gemma YAML parses but `validate_model_config` refuses its attention window. H3/H4 already exist as generic hooks for sliding windows and layer variants.
- Stock AR still passes a 4D descriptor to the LM-head timing path. The vocabulary softmax uses all batch rows, while the GEMM timer prices the one-position row dimension. Diffusion passes a flattened `B*q`-row GEMM. A one-call probe isolates the timing difference. Its aggregate effect on the fixed matrix remains open. [Probe results](project_report.md#verification-and-open-questions)
- Stock AR retains its original timing and KV-fetch reports. Diffusion now reports counts, decode GEMM FLOPs, and logical committed-prefix KV reads. Pointwise work is priced in latency. GEMM FLOPs describe matrix multiplication work, and the reported prefix KV bytes describe logical traffic rather than measured HBM transfers.

## Baselines and regression infrastructure

CI in [.github/workflows/ci.yml](.github/workflows/ci.yml) installs [requirements.txt](requirements.txt) plus pytest on Ubuntu/Python 3.12, then runs `pytest -q`. The original suite exercises DeepSeek, MLA, and MoE behavior. [Project 3 tests](tests/test_block_diffusion.py) add coverage for wide shapes, scheduling, the neutral case, memory replay, and AR FLOP accounting. The latest local run passed 46 tests and skipped two AstraSim-dependent tests. The standalone AR checker reproduced all seven frozen cases.

The pre-implementation suite passed 36 tests with the same two AstraSim skips. Current local verification used a fresh writable working directory and Python 3.12.10. The original CLI needs `-X utf8` on Windows to write its topology symbols. For regression, use this checkout's recorded baseline. Its stock smoke workload gives 0.0661 s prefill and 15.33 GiB maximum peak.

To repeat the smoke test and pytest without overwriting project outputs, run from the checkout in PowerShell.

```powershell
$repo = (Get-Location).Path
$runDir = Join-Path ([IO.Path]::GetTempPath()) ('rapid-project3-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $runDir | Out-Null
Push-Location $runDir
try {
    & "$repo/.venv/Scripts/python.exe" -B -m pytest -q -rs -p no:cacheprovider "$repo/tests"
    & "$repo/.venv/Scripts/python.exe" -X utf8 -B "$repo/run_perf.py" `
        --hardware_config "$repo/configs/hardware-config/course_project/a100_80GB_1gpu.yaml" `
        --model_config "$repo/configs/model-config/course_project/Llama3.1-8B_inf.yaml"
} finally {
    Pop-Location
}
```

Outputs are relative to the working directory under `output/LLM/`, including its `memory-summary/memory_capacity_comparison.txt`. For a new case, use a fresh working directory and a model YAML copy with that case's workload. The stock smoke test (batch 1, prompt/output 1024/1024) gave 0.0661 s prefill, 12.4618 s decode, 12.5279 s total, 0.078 s TTFT at file precision, and 15.33 GiB maximum peak (15.21 GiB final decode).

The stock AR half of the fixed evaluation was also run with temporary YAML copies and the stock A100 file. This table preserves printed precision. All six workloads fit.

| Batch | Prompt | Output | Prefill (s) | Decode (s) | Total (s) | Final decode peak (GiB) | Max peak (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 128 | 0.0366 | 1.5496 | 1.5862 | 15.04 | 15.14 |
| 1 | 512 | 256 | 0.0366 | 3.1003 | 3.1368 | 15.05 | 15.14 |
| 16 | 512 | 128 | 0.4606 | 1.7306 | 2.1912 | 16.21 | 17.91 |
| 16 | 512 | 256 | 0.4606 | 3.4786 | 3.9392 | 16.46 | 17.91 |
| 64 | 512 | 128 | 1.8208 | 2.3098 | 4.1307 | 19.97 | 26.79 |
| 64 | 512 | 256 | 1.8208 | 4.6892 | 6.5100 | 20.97 | 26.79 |

The frozen reference is [baselines/project3_ar.json](baselines/project3_ar.json). Each case records the exact simulator timing dictionary, prefill and final-decode memory peaks in GiB per GPU, maximum peak and headroom, modeled call counts, and hashes of the two standard text reports. The file also records the source commit, Python and package versions, input YAML text hashes, and the per-case model overrides. The CLI uses stock endpoint sampling (`sample_every=-1`), while the modeled AR call count is one per output position per batch.

Run the following from the checkout to compare all seven cases against the frozen reference. The checker calls the stock CLI's `run_LLM` path, captures the full-precision values returned by the timing and memory objects, and keeps the logs and standard reports in an isolated temporary directory. It compares deterministic results and report text with normalized line endings. Compare using the recorded Python and package versions for exact regression, and run pytest after each milestone.

```powershell
& .venv/Scripts/python.exe -X utf8 -B baselines/check_project3_ar.py
```

The capture used the same command with `--record baselines/project3_ar.json`. The `--record` option writes to a new filename so the original baseline can remain available for comparison.

## Milestones

### 0. Freeze the baseline and resolve the schedule definition

- [x] Read course sources, trace source and test infrastructure, and record the stock smoke case and the six AR comparisons.
- [x] Save full-precision reference values and standard report hashes with input hashes, tool versions, source commit, and the exact commands. Add a checker that reruns all seven cases against the frozen reference.
- [x] Use the explicit kickoff slide 35 schedule of `R+1` calls per block for the fixed evaluation.
- [x] Verify the neutral `b=1,R=1` setting against the one-pass AR path. Explicitly enabling the separate pass at that setting prices two forwards.
- [x] Compare one diffusion refinement at `q=1` separately from the neutral schedule. At visible key length 513, transformer-layer timing matches AR at batches 1, 16, and 64. The output-head timing matches at batch 1 and differs at 16 and 64. [Probe results](project_report.md#verification-and-open-questions)

### 1. Price one wider dense GQA decode call

- [x] Widen the dense decode shape and timing helpers. Define `q` and visible `K` separately, feed all active rows into timing and reuse the existing GQA KV grouping, and preserve the legacy AR path.
- [x] Hand-check and test `B=2, P=512, q=8` (`K=520`). Shapes include QKV `(16,4096,6144)`, score `(16,32,128,520)`, value `(16,32,520,128)`, and logits `(16,4096,128256)`. The two attention GEMMs per layer together cost `136,314,880` FLOPs. Ideal prefix reads are 4 MiB per layer per call and active K/V takes 64 KiB per layer for the batch. The baseline checker covers `q=1` CLI outputs for batch 1 and larger batches.
- [x] Check that the wide call supplies a single flattened projection and FFN shape and the expected head shape. The same attention KV operand serves the `q*g` rows in a group, and the existing one-GPU timing wrapper adds one launch per batched attention operation.

### 2. Add the opt-in block schedule and metrics

- [x] Validate the H1 `project_param.block_diffusion` model config. Preserve the stock AR route and document the accepted keys and supported workloads.
- [x] Price each block's `(P_i,q_i)` and reuse the timing for identical refinement passes. Price the optional commit separately with the head disabled. Grow the committed prefix by the emitted width, with exact summation and a shorter tail when needed.
- [x] Report time, model-call counts, GEMM FLOPs, aggregate throughput, and peak memory for opt-in runs. Preserve the AR summaries. Diffusion TTFT includes the entire first block. Energy remains outside the diffusion results.
- [x] Test both pass-count conventions against a hand-derived multi-block schedule. Verify variable prefix and key lengths, a short tail, zero output, and the exact AR neutral case.

### 3. Make peak memory and cache accounting block-aware

- [x] Reuse the same flattened memory snapshots from normal inference and memory-only mode. Size cache for the prefix plus one reusable active block, and include score scratch for split attention during decode.
- [x] Replay the last full block and a short final block when both exist. Refinement bounds the commit's peak for a fixed block because it uses the same KV slots plus logits. Use the maximum of prefill and decode for capacity.
- [x] Verify that final cache occupancy is `B*(S+O)*128 KiB` for the Llama shape and validate non-fused attention scratch and exactly one logical cache append per block. Check memory-only/timed agreement and exact AR memory-summary regression.

### Running block diffusion

Use the same isolated run-directory setup as the AR smoke test. Set the model argument to `$repo/configs/model-config/course_project/Llama3.1-8B_block_diffusion.yaml` and retain the one-A100 hardware config. Set `RAPID_MEM_ONLY=1` before launching a separate run to get the memory summary. See [PROJECT_SPEC.md](PROJECT_SPEC.md#implemented-configuration) for assumptions and defaults.

### 4. Finish the evaluation and validate on published data

- [x] Run the six matched workloads with the frozen AR setup and four refinements plus a KV-save pass per block. Verify paired YAMLs, numerical results, and output artifacts from the one-shot script. All six fit. The diffusion results below report printed precision.
- [x] Run the batch crossover and prompt-length studies on the same A100 and archive their inputs and results. The sampled batch crossover is between 24 and 32. The prompt sweep shows how the shared prefill reduces end-to-end speedup as context grows. [Supplementary results](project_report.md#supplementary-a100-studies)
- [x] Sweep all nine slide-suggested block size and refinement pairs with `R<b` at the fixed prompt and output lengths across seven batches. Compare decode latency, throughput, and peak memory against matched AR and report sampled crossover brackets for each schedule. [Schedule study](project_report.md#block-size-and-refinement-count)
- [x] Add paired AR and diffusion GEMM work accounting to the evaluation. Use `2*M*K*N` and count all intended AR head rows for the analytical FLOP total. Report the legacy timing descriptor separately from that arithmetic count. [Fixed-pair totals](project_report.md#results-from-the-fixed-matrix)
- [x] Compare diffusion throughput with published measurements at matched prompt, output, block width, batch, and refinement counts. Run the LLaDA-shaped sensitivity cases on the course A100. Record the benchmark's cache and timing differences and the comparison's interpretation limits. [Diffusion comparison](project_report.md#block-diffusion-measurements)
- [ ] Check absolute timing against a diffusion workload with a documented timing boundary and cache schedule that can be matched. [Validation requirements](PROJECT_SPEC.md#validation-and-reproducible-submission)

| Batch | Output | Decode calls | Diffusion decode (s) | Diffusion total (s) | Peak memory (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 80 | 0.9642 | 1.0008 | 15.14 |
| 1 | 256 | 160 | 1.9294 | 1.9660 | 15.14 |
| 16 | 128 | 80 | 1.2943 | 1.7550 | 17.91 |
| 16 | 256 | 160 | 2.6051 | 3.0657 | 17.91 |
| 64 | 128 | 80 | 3.3419 | 5.1628 | 26.79 |
| 64 | 256 | 160 | 6.7493 | 8.5702 | 26.79 |

### 5. Reproduce and package the submission

- [x] Add [reproduce.py](reproduce.py) and [README instructions](README.md#reproduce-the-project-3-evaluation) for the six fixed pairs. Each run archives its inputs, logs, memory reports, full-precision results, and paired tables.
- [x] Extend the one-shot entry point to regenerate the batch and prompt sweeps, paired latency and memory tables, and both figures. Document the artifact paths and retain `--fixed-only` for the original six pairs.
- [x] Include paired GEMM work totals and ratios in the fixed, batch, and prompt tables.
- [x] Include the schedule sweep and its two figures in the one-shot entry point. Provide `--schedule-only` to rerun that study independently.
- [x] Add the published-data results to the reproducible presentation outputs. The full runner now includes the validation figure, numeric tables, per-case inputs and timing records.
- [ ] Prepare the class presentation from the project report, the fixed comparison, the supplementary case study, and the validation evidence.
- [x] Verify the completed submission from a fresh fork clone using the README setup, one-shot script, and regression checks.
- [x] Confirm the submission fork opens and clones without credentials so course staff can access it.
- [ ] Submit the fork link through the course submission channel.

## Questions to carry forward

1. How closely does the simulator match a native 8-token SDAR forward on the A100 when the timed region and KV commit accounting are aligned? [Published diffusion measurements](project_report.md#block-diffusion-measurements)
2. How much do the modeled projection and attention times contribute to the observed batch crossover?
3. Optional sensitivity work includes the idealized no-extra-pass schedule and a separate analysis that prices the AR head with `B` rows. The fixed comparison uses the frozen stock AR baseline.

## Development log

- **2026-11-24** — Reviewed the four course documents, both readmes, and `PROJECTS.md`. Added the three project Markdown files. Confirmed H2 rejects `q=8`, the example scheduler fields are ignored, and Gemma's sliding window is explicitly refused. Reproduced the stock smoke case and the six required AR controls with temporary YAMLs. Isolated pytest run passed 36 tests with two AstraSim skips. Simulator source, shared YAMLs, and course documents were left untouched. No commits or pushes.
- **2026-11-24** — Captured the stock smoke case and six required AR controls at full simulator precision on `ce9bfe7`. Added the frozen JSON and the standalone checker under `baselines/`. The checker reproduced all seven cases exactly. The isolated pytest run again passed 36 tests with two AstraSim skips.
- **2026-11-24** — Implemented H1 opt-in config, H2 wide shapes and timing, exact block scheduling, and shared peak-memory replay. All seven frozen AR controls still matched exactly. Pytest passed 45 tests with two AstraSim skips. Ran the six fixed diffusion workloads using the extra-commit-pass convention and checked memory-only, empty-prompt, and no-extra-pass CLI variants.
- **2026-11-24** — Added and ran `python reproduce.py` for the six fixed pairs. Verified the six AR timing and memory records against the frozen JSON, and the six diffusion rows against the previously recorded results. The README and project report document the run directory and generated tables. The full KV-commit sensitivity remains deferred.
- **2026-11-24** — Confirmed kickoff slide 35's explicit `R+1` schedule for the fixed evaluation. Rechecked the generated six-pair artifacts and reran the full suite with 45 passed and two AstraSim skips. Synchronized the project docs and checklist with the completed work.
- **2026-11-24** — Audited the checkout and reran `python -B reproduce.py` in the Python 3.12.10 environment. All 39 generated files matched the prior archive byte for byte. The local rerun is under `output/project3_evaluation/20261125T012053054071Z/`, with a UTC directory stamp. The AR checker matched all seven frozen cases, and isolated pytest passed 45 tests with two AstraSim ET conversion skips. Recorded a separate one-position refinement comparison and updated the open evaluation and submission milestones. [Verification](project_report.md#verification-and-open-questions)
- **2026-11-24** — Added the batch and prompt-length sweeps to the one-shot suite and ran `python -X utf8 -B reproduce.py` under Python 3.12.10. Verified all 13 pairs, their archived inputs and reports, both figures, and exact agreement of the six fixed records with the prior run. All 26 simulations fit the modeled A100 capacity. The AR checker matched all seven frozen cases, and isolated pytest passed 45 tests with two AstraSim ET conversion skips. The run and plots are under `output/project3_evaluation/20261125T015047059126Z/`. [Supplementary results](project_report.md#supplementary-a100-studies)
- **2026-11-24** — Reviewed the two suggested readings and identified A100 measurement candidates for quantitative AR timing and block-diffusion batch scaling. Compared two existing simulation rows with Chen's measured medians as a preliminary check. The matched per-step run remains open. [Published measurements review](project_report.md#published-measurements-review)
- **2026-11-24** — Read the diffusion points in Kim et al. Figure 5 and ran four LLaDA-shaped Rapid-LLM cases with `reproduce.run_case` under Python 3.12.10. The inputs use one course A100, 512 input and 128 output tokens, 32-token blocks, batches 1 and 16, and four or eight refinements plus a separate commit. Verified the 20 and 36 decode calls and both throughput denominators from the archived JSON. The measured rate grows by about 1.9× at batch 1 and 1.4× at batch 16 when halving the refinements, versus 1.81× modeled decode at both batches. Logged the source's approximate cache and timing limits, the Optimus BD8 reference, and the FOCUS serving baseline. [Results and reproduction](project_report.md#block-diffusion-measurements)
- **2026-11-26** — Added exact AR decode GEMM work to `python -X utf8 -B reproduce.py` and paired totals and ratios to all three study tables. AR uses the dense decode shapes at every key length and counts every vocabulary projection row. Diffusion reuses its simulator total. The full Python 3.12.10 rerun matched an independent arithmetic calculation for all 13 pairs. The six fixed pairs each use 4.93× as many GEMM FLOPs in diffusion, and the 8,192-token prompt pairs reach 4.95×. All prior JSON fields and 81 other archived files matched the previous full run. `python -X utf8 -B baselines/check_project3_ar.py` matched all seven frozen cases. The isolated pytest run with `-p no:cacheprovider` passed 46 tests with two AstraSim ET conversion skips. [Paired tables](docs/case_studies/summary.md) · [Archived results](docs/case_studies/results.json)
- **2026-11-28** — Added 16 literature-comparison workloads across three sources. The four earlier refinement-rate results reproduce. Matched the Chen 30-step median protocol, tested the diffusion OOM boundary in Kim Figure 4b, and compared six AR memory footprints from Nie Table 11. Fixed duplicate step-zero sampling when pricing every AR position. The seven frozen AR checks match exactly. The suite passed 47 tests, with two AstraSim-dependent skips. Verified the complete command regenerated all 13 course pairs plus the 16 validation cases. The standalone and combined results JSON, tables and validation PNG matched byte for byte. Run `python compare_published.py` for validation alone or `python reproduce.py` for the complete evaluation. [Results, assumptions and figure](project_report.md#published-data-comparisons)
- **2026-11-30** — Added the block size and refinement sweep to the one-shot runner and ran `python -X utf8 -B reproduce.py --schedule-only --jobs 6` with Python 3.12.10. Completed 63 diffusion simulations and seven shared AR controls at prompt 512 and output 128. All fit. AR caught up within the tested range for seven schedules. `(8,2)` and `(16,2)` stayed ahead through batch 64. Checked exact calls, GEMM FLOPs, diffusion KV traffic and occupancy, throughput, capacity, and crossover classifications. The overlapping records matched the previous archive. A check of the full runner with archived inputs verified deduplication and regenerated all four figures. The AR checker matched all seven baselines, and isolated pytest passed 46 tests with two AstraSim ET conversion skips. The crossovers are sampled brackets for one prompt length, and output quality across refinement budgets remains open. [Schedule report](project_report.md#block-size-and-refinement-count) · [Archived tables and plots](docs/case_studies/schedule/summary.md)
- **2026-11-30** — Reran `python -X utf8 -B reproduce.py --fixed-only` after the schedule study was added. All six paired result records matched the previous archive exactly.
- **2026-11-30** — Reconciled the schedule sweep with published-comparisons commit `b3a4193` in an isolated preview. The full command now runs both studies. Checked the full command and both restricted modes with archived records. Ran `python -X utf8 -B compare_published.py --output-dir output/merge-published` and matched all 16 numeric records and the table text to the GitHub snapshot. Isolated pytest passed 47 tests with two AstraSim ET conversion skips, and all seven frozen AR workloads matched exactly.
- **2026-11-30** — Cloned the default branch of the public submission fork without credentials. Followed the Windows README setup with Python 3.12.10 and ran `python -X utf8 reproduce.py --jobs 6`. Run `20261201T024339527067Z` matched all 84 course and 16 published comparison numeric records and regenerated all five figures. Pytest passed 47 tests with two AstraSim-dependent skips, and all seven frozen AR cases matched exactly.
