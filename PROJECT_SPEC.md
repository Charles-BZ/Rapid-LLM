# Project 3 specification

Extend Rapid-LLM's analytical inference model to price block diffusion and compare it with autoregressive (AR) decoding on the same dense Llama-3.1-8B shape and single A100 80 GB. The comparison should explain when fewer weight and KV reads offset the repeated work of refining a block, and how that trade-off moves with batch size and context length.

## Sources and scope

| Source | What it establishes |
| --- | --- |
| ECE201C RAPID-LLM Projects, pp. 1–2 | Page 1 gives the common scope, the fixed Project 3 evaluation, and its minimum metrics. It asks for additional case studies after the fixed evaluation. |
| ECE201C RAPID-LLM Project Options v10, slides 1–2 and 15–22 | Slide 1 asks for published-data validation and hardware-oriented case studies. Slides 16–21 describe attention, the extra cache pass, the neutral one-call check, and FLOP reporting. Slide 22 labels the proposed evaluation preliminary. |
| RAPID-LLM for ECE201C, slides 7–14, 23–28, 34–35, 41–43 | Explains the analytical architecture, example outputs, exact AR regression goal, and the block schedule. Several code paths and YAML examples describe a different checkout. |
| ECE201C Project Code Submission, one page | Specifies the accessible individual fork, README, one-shot script, and fresh-clone check. |
| [COURSE_README.md](COURSE_README.md), [README.md](README.md), [PROJECTS.md](PROJECTS.md) | Describe checkout-specific hooks and invocation. `PROJECTS.md` repeats the assignment sheet. |

The workload is inference only. Use a Llama-shaped analytical model for both modes, unchanged prompt prefill for the first implementation, and a synchronous batch with a fixed schedule. Options slide 22 limits the project to timing and memory modeling. Token sampling, mask-filling code, custom GPU kernels, training, and text-quality evaluation are outside that scope. Llama-3.1-8B supplies dimensions and precision assumptions for the comparison.

## Fixed evaluation and reporting

Run every pair below using the supplied [Llama model YAML](configs/model-config/course_project/Llama3.1-8B_inf.yaml) as the template and the unchanged [one-A100 hardware YAML](configs/hardware-config/course_project/a100_80GB_1gpu.yaml). The hardware YAML uses BF16 storage for parameters, activations, and KV, an analytical backend by default, and 80 GiB capacity.

| Setting | Required values |
| --- | --- |
| Batch `B` | 1, 16, 64 |
| Prompt `S` | 512 tokens per sequence |
| Output `O` | 128 and 256 tokens per sequence |
| Block size `b` | 8 |
| Refinement rounds `R` | 4 |
| Control | Stock AR for each paired workload |

This is six paired workloads and twelve runs for a single diffusion convention. For each model YAML copy set `model_param.global_batch_size = B`, `decode_len = O`, and `seq_len = S + O` (640 or 768). The stock model file has `B=1`, `seq_len=2048`, and `decode_len=1024`, which is useful as a smoke test.

- **Assignment sheet minimum.** Report modeled total latency, model calls, and peak memory. Show prefill and decode times beside total time (`T_total = T_prefill + T_decode`). Show decode calls per synchronous batch and label prefill separately, so readers can also determine total forward calls. For `S>0` the model prices one prompt pass.
- **Additional slide metric.** Options slide 21 also asks for FLOPs. Report modeled decode FLOPs per batch and declare the coverage. Use `2MKN` per GEMM, multiplied by the independent batch count for a batched GEMM. Count each layer once per pass and the LM head once per applicable pass. The one-shot AR work calculation sums over all `O` decode positions at visible key lengths `S+1` through `S+O` and counts `B` rows in each LM-head GEMM. Pointwise work contributes to latency. The GEMM-only work totals and diffusion-to-AR ratios appear in the generated summary. [Evaluation runner](reproduce.py)
- **Case-study metrics.** Options slide 22 suggests latency and tokens/s against AR and a peak-memory comparison. Report decode throughput as `B*O/T_decode`, per-sequence decode throughput as `O/T_decode`, and optional end-to-end throughput as `B*O/T_total`. Use emitted tokens in throughput denominators. State the timing boundary and mark any over-capacity result infeasible using the maximum per-GPU peak.
- **Optional diagnostic metrics.** Decode speedup `T_decode,AR / T_decode,diff`, end-to-end speedup, logical KV read and commit bytes, position-passes, and per-operator FLOPs/byte help explain break-even. If reporting time to first token for diffusion, specify whether the first block is emitted after its last refinement or after the commit pass. AR currently uses prefill plus the first decode call.

### Implemented configuration

The [runnable diffusion YAML](configs/model-config/course_project/Llama3.1-8B_block_diffusion.yaml) uses the required Llama model shape and starts at batch 1, prompt 512, and output 128. Use the same CLI and hardware config as the AR run. The H1 block sits alongside `model_param`.

```yaml
project_param:
  block_diffusion:
    block_size: 8
    refine_rounds: 4
    separate_commit_pass: true
```

- An absent block selects stock AR. The implementation supports single-GPU analytical inference for dense MHA and GQA. Block size and refinement rounds are positive integers.
- `separate_commit_pass: true` implements the slide schedule used for the fixed evaluation. It prices an additional transformer pass per block, including the terminal block. That pass reuses the active K/V slots and omits the output head. `false` models an idealized commit from the last refinement without an extra pass. The default is `true` except at `b=1,R=1`, where it is `false`. The one-position, one-pass setting uses the legacy AR path for exact neutral regression. An explicit `true` still prices two passes there.
- The simulator sums one representative timing per refinement and commit pass type for each block. A short final block uses its actual query width. `inference_param.sample_every` retains its meaning for AR. Diffusion TTFT includes the full first block, including its commit when enabled.
- Block memory reserves prefix KV and one set of active-block slots, then adds transient QKV, materialized attention scores, and other activation estimates from the existing replay. Both modes of memory estimation check the last block of each width. Refinement also has logits, so it bounds the commit peak for the same width and context under the shared-buffer assumption.
- Diffusion reports GEMM-only batch decode FLOPs and logical committed-prefix KV traffic. The refinement LM head uses `B*q` rows. The one-shot evaluation reuses the diffusion total and calculates the AR total from the dense decode shapes. The frozen AR timing path uses its legacy LM-head descriptor, which understates the projection's batch dimension for `B>1`. Keep this difference in view when interpreting large-batch speedups.

### Suggested additional case studies

The assignment requires additional case studies but leaves the choice open. Options slide 22 proposes `S ∈ {2048,8192,32768}`, `O=128`, `B ∈ {1,8,32,64}` or the largest feasible batch, `b ∈ {4,8,16,32}`, and `R ∈ {2,4,8}` with `R<b`. Plot latency and tokens/s versus `(b,R)` alongside AR, and plot peak memory. Locate the crossover where AR catches up when it exists. This grid and `R<b` are suggestions for the sweep, with no stated general input restriction.

The batch and prompt sweeps keep `O=128`, `b=8`, and `R=4` with a separate commit on the same A100. The batch crossover holds `S=512` and uses `B ∈ {1,16,24,32,48,64}`. The prompt sweep uses `S ∈ {512,2048,8192}` at `B=1` and `B=16`.

The schedule sweep uses the nine suggested `(b,R)` pairs with `R<b`, one KV-commit pass per block, `S=512`, `O=128`, and `B ∈ {1,8,16,24,32,48,64}`. Holding the prompt at 512 makes each result comparable with the original crossover and the fixed evaluation. Each batch shares its matched stock AR run across diffusion schedules. The study plots decode and total latency, aggregate decode tokens/s, and both decode and overall per-GPU peak memory against AR. It brackets every observed transition from diffusion faster to AR at least as fast using adjacent feasible samples. The brackets give sampled endpoints, and results apply to the tested batch range. The runner shares overlapping workloads and archives each distinct run. [Reproduction instructions](README.md#reproduce-the-project-3-evaluation)

A max-fit batch study or comparison using the existing H100 config is optional, with the hardware choice question below still open.

## Modeling definitions

Let `B` denote sequences per batch, `S` prompt tokens per sequence, `O` output tokens per sequence, `b` nominal block size, `R` refinement calls per block, `q_i` the active positions in block `i`, `P_i` the already committed prefix length, `K_i` the key length visible to each active query, and `L` the number of transformer layers. The implementation uses `N=ceil(O/b)`, `q_i=min(b,O-i*b)`, `P_i=S+i*b` for zero-based `i`, and `K_i=P_i+q_i`. For `O=0` there are zero decode blocks.

- AR call `j` has `q=1`, prefix length `S+j` and key length `S+j+1` for `0 ≤ j < O`. AR prices `O` decode calls. Within each block-diffusion call, only the active `q_i` positions are projected and updated. Each active row attends to all `P_i` committed keys and all `q_i` block keys, including itself and subsequent positions in the block. There are `q_i*K_i` query-key pairs per query head. The prefix length stays fixed through the block and grows by `q_i` after commit. The prefix and all earlier blocks can retain their K/V. Options slides 16–21
- The slide schedule uses `C=(R+1)*ceil(O/b)` decode forward calls. With `b=8,R=4`, the fixed workloads with `O=128/256` use `80/160` calls and `640/1280` position-passes per sequence. The schedule costs `Σ_i (R*t_refine(P_i,q_i) + t_commit(P_i,q_i))`. An optional idealized within-budget commit would use `R*ceil(O/b)` calls. Call counts alone do not predict latency.

### Operator shapes and arithmetic

Use `H` for hidden size, `A` for query heads, `G` for KV heads, `d` for head width, `g=A/G` for query heads per KV head, `F` for the FFN width, and `V` for vocabulary size. The stock Llama parameters are `H=4096`, `A=32`, `G=8`, `d=128`, `g=4`, `F=14336`, `V=128256`, `L=32`. Below, `(M,K,N)` denotes an ordinary GEMM and `(batch,M,K,N)` denotes independent GEMMs.

| Operator | Dense GQA shape per diffusion call |
| --- | --- |
| QKV projection | `(B*q, H, (A+2G)*d)` |
| Attention scores `QKᵀ` | `(B*G, q*g, d, K_i)` |
| Attention values `AV` | `(B*G, q*g, K_i, d)` |
| Attention output projection | `(B*q, A*d, H)` |
| SwiGLU gate/up and down | `(B*q,H,2F)` and `(B*q,F,H)` |
| LM projection when used | `(B*q,H,V)` |

Keeping `q*g` in the row dimension allows queries in the same group to share a K or V operand. The two attention GEMMs together cost `4*B*A*q*K_i*d` FLOPs. Score softmax scales with `B*A*q*K_i` elements. Norms, residuals, gating, and vocabulary softmax scale with the active positions. Weight matrices retain the same size across calls. They are logically read once per applicable call and shared across sequences and positions. Tiled physical traffic can differ because of cache capacity, alignment, occupancy, and write-back. [llm_util.py](llm_util.py) · [inference_timing.py](inference_timing.py) · [train_timing.py](train_timing.py)

### KV traffic, capacity, and hardware

On one GPU, one prefix token per sequence consumes `c = 2*G*d*s_KV` bytes per layer, where `s_KV` is bytes per KV element. Here `c=4096` bytes, or 128 KiB per token per sequence across 32 layers. An ideal committed-prefix read is `L*B*c*P_i` per call across layers, and a commit appends `L*B*c*q_i` bytes once per block. With slide scheduling, ideal accumulated prefix reads are `L*B*c*Σ_i[(R+1)*P_i]` if the commit pass reads the same prefix. Active-block K/V is recomputed each refinement and can incur scratch traffic. Track it separately from the committed-prefix reads. The current AR console's KV-fetch formula uses an endpoint proxy, so preserve its output for regression and label any exact logical traffic calculation separately.

Resident memory consists of weights, persistent committed KV, and live temporaries. At block start the committed cache is `L*B*c*P_i`. Final cache occupancy is `L*B*c*(S+O)` under either schedule, the same as AR for the same output. For example, final KV alone is 6 GiB at `B=64` and `O=256`. During a call the live footprint can include active-block K/V, QKV/context and FFN activations, score buffers, and logits. Use the chosen buffer and attention policy to determine lifetimes and avoid counting an in-place cache commit twice. Peak is the maximum over prefill and decode, including relevant refinement and commit snapshots. Do not multiply peak by the number of rounds.

The roofline intuition is compute time proportional to `FLOPs/effective_FLOP_rate` and bandwidth time proportional to `bytes/bandwidth` at each memory level. The simulator accounts for tiling, utilization, latency, and launch costs. With a wide block, weight and prefix reuse raise arithmetic intensity and can improve GEMM utilization. Repeated passes increase FLOPs per emitted token. High `B` already amortizes weight reads in AR and may push diffusion into a compute-limited or memory-capacity-limited regime. Use measured model outputs and operator breakdowns to locate the crossover. The nominal ratio `b/calls_per_block` is a call-count ratio, with different latency per call.

For a long prefix (`P_i ≫ q_i`), dividing just the attention GEMM FLOPs by ideal prefix KV bytes gives about `2*g*q_i/s_KV` FLOPs per byte. In the Llama configuration that proxy rises from about 4 at `q=1` to 32 at `q=8`. Batch cancels in this ratio because every sequence has its own KV. In a shared projection, the weight-read-only ratio instead rises with `B*q`. These are component-level estimates. Score and activation traffic, HBM reloads, and utilization can change the actual bottleneck.

## Course conventions and implementation choices

| Question | Evidence and current handling |
| --- | --- |
| How is the final cache pass counted? | Handout p. 1 and `PROJECTS.md` summarize the `R` refinement calls. Options slides 16–21, kickoff slides 34–35, and the current `COURSE_README.md` describe a separate KV-save forward. The fixed evaluation uses `R+1` forwards per block. |
| What does neutral `b=1,R=1` mean? | Options slide 21 asks for one-call `q=1` timing equality. Kickoff slides 28 and 35 ask for whole-decode equality. The tested neutral setting uses one total pass through the stock AR path. Explicitly enabling a separate commit gives two forwards per token. Timing one refinement at `q=1` matches the AR transformer layer and exposes the known output-head timing difference at larger batch. [Verification](project_report.md#verification-and-open-questions) |
| What does the commit pass compute? | The slides specify saving final KV. This checkout prices a transformer forward with the same rectangular attention as refinement and omits the unused LM-head work. The separate pass is charged for every block, including the terminal block. |
| Which config and decode-loop interface apply? | Kickoff slides 24 and 35 illustrate scheduler fields under `inference_param`. This checkout implements the opt-in schedule through H1's `project_param.block_diffusion`. Under `inference_param`, the checkout reads `sample_every` for AR. |
| Are hardware variants allowed in additional studies? | The handout says all evaluations use the one-A100 config and shared hardware configs must be preserved, while it also encourages varying hardware, model, or workload. Options slide 1 permits reasonable ablations. Keep mandatory and initial supplementary studies on the A100. Treat existing alternate hardware or local what-if copies as optional and seek clarification before including them as official results. |
| How are tails, attention kernels, prefill, and KV scratch handled? | A short final block uses its actual width. The supplied Llama uses stock FlashAttention prefill. Block decode prices separate score, softmax, and value operations over rectangular attention, materializes score scratch in memory replay, and uses one set of active-block KV slots. |
| Which figures and tolerances are required? | The handout requires total time, calls, and peak memory. Options adds FLOPs, and its preliminary sweep asks for latency/tokens/s and memory plots. Options slide 1 asks for validation against published data, without a numerical acceptance threshold. Kickoff slide 19's 10% aggregate error describes earlier simulator validation. Show full required metrics and publish discrepancies with their measurement conditions. |

## Validation and reproducible submission

1. Preserve feature-off AR results for identical inputs. Kickoff slide 28 asks for exact regression before and after edits. This checkout uses [the seven-case baseline checker](baselines/check_project3_ar.py) and pytest. Track one-call `q=1` timing and whole-decode parity in the one-pass neutral setting separately. [Verification](project_report.md#verification-and-open-questions)
2. Independently check shapes, traffic, launch count, FLOPs, call counting, and replay occupancy against hand-computed examples. Compare sparse sampling with exact discrete block summation before using an approximation in an experiment.
3. Validate against published data per Options slide 1. Record the source, metric boundary, model shape, device, precision, batch, context/output lengths, cache protocol, and number of forwards. Compare numerical error when a workload can be matched and label trend comparisons when conditions differ. Kim et al. Figure 5 provides a diffusion refinement-count sweep at prompt 512 and output 128, with 32-token blocks and approximate prefix and suffix KV reuse. `K=16` and `32` map to four and eight refinements per block. Optimus Figure 1 gives a native 8-token SDAR-8B reference on the A100 80 GB with a confidence-based schedule. FOCUS Figure 6 provides labeled end-to-end throughput for the LMDeploy SDAR-8B-Chat diffusion baseline. [Diffusion comparison and reproduction commands](project_report.md#block-diffusion-measurements) · [Kim et al., Figure 5](https://arxiv.org/html/2510.04146v2#A3) · [Optimus, Figure 1](https://arxiv.org/html/2605.24832v1#S1.F1) · [FOCUS, Figure 6](https://mcanini.github.io/papers/focus.icml26.pdf#page=7)
4. Read the two sources suggested on Options slide 22. The Block Diffusion paper's Algorithm 2 supports checking the separate cache update and its Table 7 provides forward-count evidence for other models and schedules. LLaDA provides masked diffusion background. [Block Diffusion (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/file/7ede97c3e082c6df10a8d6103a2eebd2-Paper-Conference.pdf) · [Large Language Diffusion Models (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html)
5. Submit a GitHub link to your own fork containing the finished code and give course staff access. The README must state setup and dependencies, required inputs, exact commands, output locations, and which generated files reproduce the presentation's plots, tables, and metrics. Include a Python or shell script that runs all case studies and regenerates the presentation results in one command after setup, and document that command. Verify both README and script from a fresh clone of the fork before submission. The supplied materials give no due date, presentation format, or separate report requirement. Code Submission
