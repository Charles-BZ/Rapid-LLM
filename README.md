# RAPID-LLM Project 3 Block Diffusion

RAPID-LLM estimates how long a large language model takes to run on given hardware, and how much
GPU memory it needs. It does not run the model. It turns the model shape (layers, hidden size,
heads, experts) into matrix multiplications and other operations, prices each one from the GPU's
compute rate and memory bandwidth, adds communication time when several GPUs work together, and
adds everything up.

Project 3 compares block diffusion with autoregressive (AR) decoding for BF16 Llama-3.1-8B
on one modeled A100 80 GB. The evaluation uses the CPU-based analytical backend and the
checked-in model shapes, so it needs no GPU, model weights, or external benchmark data.
[Project report](project_report.md) · [Course simulator guide](COURSE_README.md)

## Setup (Python 3.12)

Clone the submission fork and run setup and reproduction from the repository root.

```bash
git clone https://github.com/Charles-BZ/Rapid-LLM.git
cd Rapid-LLM
```

The default branch is `project3-block-diffusion`. The Python dependencies are pinned
in [`requirements.txt`](requirements.txt). Pytest is for the optional test suite.

On macOS or Linux, create and activate a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
```

On Windows PowerShell, use the virtual environment's interpreter directly.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pytest
```

## Reproduce the Project 3 evaluation

The archived results cover the fixed pairs, batch crossover, and prompt sweep from
run `20261129T022758613187Z`. The block-size and refinement results come from
run `20261201T020221960082Z`. Both archives link their figures and tables.
[Fixed, batch, and prompt results](docs/case_studies/summary.md) · [Block-size and refinement results](docs/case_studies/schedule/summary.md) · [Published-data comparisons](docs/case_studies/published/tables.md)

After setup, run this command from the repository root.

```bash
python reproduce.py
```

On Windows PowerShell, use UTF-8 for simulator reports.

```powershell
.\.venv\Scripts\python.exe -X utf8 reproduce.py
```

The runner reads the checked-in course [A100 hardware YAML](configs/hardware-config/course_project/a100_80GB_1gpu.yaml)
and [AR](configs/model-config/course_project/Llama3.1-8B_inf.yaml) and
[block diffusion](configs/model-config/course_project/Llama3.1-8B_block_diffusion.yaml) model YAMLs.
It generates and saves the per-workload model YAMLs. All diffusion schedules use a separate
KV-commit pass. The first three studies keep block size 8 and four refinements. The published
reference values are included in [the comparison script](compare_published.py).

| Study | Batch | Prompt tokens | Output tokens |
| --- | --- | --- | --- |
| Required fixed matrix | 1, 16, 64 | 512 | 128, 256 |
| Batch crossover | 1, 16, 24, 32, 48, 64 | 512 | 128 |
| Prompt-length sweep | 1, 16 | 512, 2,048, 8,192 | 128 |
| Block size and refinement sweep | 1, 8, 16, 24, 32, 48, 64 | 512 | 128 |

The last study runs all nine `(b,R)` pairs with `b ∈ {4,8,16,32}`, `R ∈ {2,4,8}`,
and `R<b`. The suite reuses one AR run per workload and the overlapping `(8,4)`
runs, for 84 course simulations before the 16 published-data comparisons.
The full run is CPU-intensive and can take tens of minutes. Add `--jobs 6` to the full command to price the
schedule sweep with six worker processes. Use `--fixed-only` for the six required pairs or
`--schedule-only` for the schedule sweep by itself.

The script prints the path to its new timestamped directory under `output/project3_evaluation/`.
Open `summary.md` for paired tables and `results.json` for full-precision modeled results.
The `studies` mapping identifies the workloads for the original three studies.
The `schedule_sweep` object contains the nine schedules, the matched AR and diffusion
records for each batch, and the observed crossover brackets.
In each run's JSON record, `aggregate_decode_tokens_per_s` is the batch rate and
`timing.decode_tokens_per_s.overall` is the per-sequence rate.
Each mode's `decode_gemm_flops` records its exact batch total as an integer. The summary
tables show the paired totals in TFLOP (10^12 operations) and the diffusion-to-AR ratio.
The work count covers the transformer and vocabulary GEMMs during decode. The AR count
includes every sequence's vocabulary projection row and sums over every decode step.
Each case directory under `cases/b<B>-s<S>-o<O>/` has its own `model.yaml`, `simulator.log`,
and `output/LLM/memory-summary/memory_capacity_comparison.txt`. The mode directories are
`ar`, `diffusion` for the original studies, and `diffusion-b<BLOCK>-r<R>` for schedule variations.
The copied hardware input is `hardware.yaml` at the run root. Use `--output-dir PATH` to
choose a different parent directory.

Use these files in the timestamped run directory for the presentation.

| Presentation result | Reproduced output |
| --- | --- |
| Six required pairs with prefill, decode and total latency, forward calls, throughput, peak memory, and decode GEMM work | `summary.md` under **Fixed evaluation**, with full precision in `results.json` |
| Batch crossover and aggregate decode throughput for block size 8 with four refinements | `plots/batch_crossover.png` and **Batch crossover** in `summary.md` |
| Prompt-length effects on decode and total speedup and memory | `plots/prompt_length.png` and **Prompt-length sweep** in `summary.md` |
| Block size and refinement trade-offs in latency, throughput, and peak memory, plus each schedule's AR crossover | `plots/schedule_metrics.png`, `plots/schedule_crossovers.png`, and **Block size and refinement sweep** in `summary.md` |
| Published AR timing and memory comparisons, diffusion refinement throughput, and the observed diffusion capacity limit | `published/published_comparisons.png`, `published/tables.md`, and `published/results.json` |

The tables mark runs that exceed modeled capacity. Crossover brackets use consecutive
sampled batches that fit in both modes. The published `results.json` includes source values,
individual AR step timings, and simulated metrics. To regenerate just the published-data
comparisons, run `python -X utf8 compare_published.py`. It writes a timestamped directory under
`output/published_comparisons/`.

Run `python -X utf8 -m pytest -q` for the optional unit tests. Use
`.\.venv\Scripts\python.exe` in place of `python` if you followed the Windows setup.

The Windows instructions were verified from a fresh public clone with Python 3.12.10.
With `--jobs 6`, the run reproduced the archived numbers for all 84 course simulations
and 16 published comparisons and regenerated all five figures. The unit suite passed
47 tests and skipped two that require the optional AstraSim trace backend.

To check stock AR against its frozen reference, run `python -X utf8 baselines/check_project3_ar.py`.
The checker covers six fixed AR workloads and the original AR smoke case.

For one block-diffusion run, use the example model YAML.

```bash
python -X utf8 run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml --model_config configs/model-config/course_project/Llama3.1-8B_block_diffusion.yaml
```

This example uses batch 1, a 512-token prompt, and 128 output tokens. Direct `run_perf.py` calls
recreate `output/LLM/` in the working directory. Use the one-shot script to archive separate
outputs for the fixed workloads.

## Running one config

```bash
python -X utf8 run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config configs/model-config/course_project/Llama3.1-8B_inf.yaml
```

Results go to `output/LLM/`: `LLM_inference_results.txt` repeats the summary, and
`memory-summary/memory_capacity_comparison.txt` gives the prefill, decode and maximum peak memory
per GPU. The lines that matter on screen:

```
[decode] sample step 0: seq_len=1025, time=0.0121s
[decode] sample step 1023: seq_len=2048, time=0.0122s
[prefill] time: 0.0661s, [decode] time: 12.4618s, [total] time: 12.5279s
[kv-cache] prefill_store=0.1 GiB, decode_store=0.1 GiB, decode_fetch=192.0 GiB
LLM time to first token: 0.08s
Aggregate decode throughput tok/s (batch=1, replica_count=1): start=82.40, mid(token 512)=82.17, end=81.94
```

- `sample step`: one decode step (one new token for every sequence) at that context length.
- `prefill` processes the prompt once; `decode` generates all output tokens; time to first token
  is prefill plus the first decode step.
- `kv-cache`: key/value bytes written in prefill and decode and read in decode. `tok/s`: tokens
  per second over the whole batch at the start, middle and end of decoding.

## Configs

Put all your settings in the model config. The hardware configs are shared: do not edit them.

`configs/model-config/course_project/` holds the four project models, and
`configs/hardware-config/course_project/` the GPUs used in the course.

| Model config | What it is |
|---|---|
| `course_project/qwen3_30b_a3b_inf.yaml` | Qwen3-30B-A3B, mixture of experts (Project 1) |
| `course_project/gemma_3_4b_inf.yaml` | Gemma 3 4B text model with sliding window (Project 2) |
| `course_project/Llama3.1-8B_inf.yaml` | Llama-3.1-8B, dense AR baseline (Project 3) |
| `course_project/Llama3.1-8B_block_diffusion.yaml` | Llama-3.1-8B, opt-in block diffusion (Project 3) |
| `course_project/mimo_7b_inf.yaml` | MiMo-7B base model, dense (Project 4) |
| `Llama3.1-70B_inf.yaml`, `Llama3.1-405B_inf.yaml` | larger dense Llama models |
| `DeepSeekV3_inf.yaml`, `GLM4.7_358B_inf.yaml` | large mixture-of-experts models |
| `minicpm3_4b_inf.yaml` | a small dense model with MLA attention |

| Hardware config | What it is |
|---|---|
| `course_project/a100_80GB_1gpu.yaml` | one A100 80 GB (all project evaluations) |
| `course_project/a100_80GB.yaml` | two A100 80 GB, tensor parallel (tp: 2) |
| `course_project/H100_SXM5_80GB.yaml` | one H100 SXM5 80 GB |
| `waferscale_20v100_80hbm.yaml` | 20 V100-class GPUs in one node, tensor parallel |

The Gemma file is refused until Project 2 is done; delete its `window:` block to run it as a dense
model. Units: in the YAML files `GB` means 2^30 bytes (as a bandwidth, 2^30 bytes per second);
latencies are in seconds.

## Changing the inputs

In the model YAML, under `model_param`: `global_batch_size` is the number of sequences served
together (B), `decode_len` the decode (output) tokens per sequence, and `seq_len` the prefill plus
decode tokens. To change only the output length, change both by the same amount.
For AR, `inference_param.sample_every: -1` prices the first and last decode steps by default.
Use `sample_every: N` with `N > 1` to price intermediate steps at interval `N`.
Use `N=1` to price every step, including the first and last exactly once.

Your own inputs (link bandwidth and latency, window size, block size, number of guesses, and so
on) go in a `project_param:` block in the model YAML; see H1 in [COURSE_README.md](COURSE_README.md).

## How a decode step is priced

1. `TimeCalculationLLMInference.calc_total_inference_time` (inference_timing.py) runs prefill
   and peak memory in `calc_time`, then decode in `calc_decode_time`, which hands over to
   `DecodeGraph.build_decode_graph` (simulate_inference_graph.py).
2. `build_decode_graph` picks the sampled steps (`_generate_sample_points`; by default only the
   first and last step), computes the GEMM shapes for the current context length
   (`llm_util.process_decode_gemm_shapes`, which calls `autoregressive_decoder_gemm`) and calls
   `_execute_decode_step`.
3. `_execute_decode_step` makes a fresh timing object and calls `prepare_decode_graphs`
   (inference_timing.py).
4. `prepare_decode_graphs` calls `_build_decode_transformer_results` for a dense layer and, for
   MoE models, an MoE layer. Each call returns a table of operations (`qkv_proj`, `attention`,
   `ffn1`, ...) and a `node_breakdown` holding the per-layer time `transformer_time_f` and the
   output-head time `linear_softmax_f`.
5. `_prepare_execution_graphs` (train_timing.py) turns these into a graph of layers
   (simulate_train_graph.py), and `LLMExecutionDispatcher.run` (llm_execution.py) returns the
   step time.
6. `_integrate_decode_samples` joins the sampled steps with straight lines (trapezoid rule) to
   get the total decode time.

Block diffusion follows the same operator timing and graph execution path. It prices all active
positions against the committed prefix plus the current block and sums the cost of every block.
In the fixed evaluation, each block runs `R` refinement passes and one KV-save pass. The
modeled first output arrives after the first block and its commit. See
[the implemented configuration](PROJECT_SPEC.md#implemented-configuration).

Peak memory comes from `calc_time`, which calls `MemoryEstimator.build_memory_data` (memory_estimation.py) for
weights, KV cache and activations, then `simulate_peak`, which replays the layer graph
(simulate_train_graph.py). Going over the GPU's memory prints a warning; it does not stop the run.
