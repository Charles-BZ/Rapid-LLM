"""Reproduce Project 3 literature comparisons on the course A100 from the repository root."""

import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
from pathlib import Path
from platform import python_version
from statistics import median

import yaml

import config
from inference_timing import TimeCalculationLLMInference
from reproduce import AR_MODEL, DIFFUSION_MODEL, HARDWARE, ROOT, run_case


# Chen, Table 9, observed A100 median ms/step. Kim, Figure 5 upper right,
# aggregate tok/s read to ~5 tok/s. Nie, Table 11, cached AR column in reported GB.
CHEN = {2048: 19.32, 4096: 22.54, 8192: 29.02, 16384: 41.54}
KIM = {(1, 4): 170, (1, 8): 90, (16, 4): 380, (16, 8): 265}
NIE = {(512, 512): 16.32, (512, 1024): 16.43, (512, 2048): 16.73,
       (1024, 512): 16.36, (1024, 1024): 16.41, (1024, 2048): 16.74}


def chen_steps(case_dir, hardware_path, prompt, template):
    """Price each exact AR step and discard five warmup positions."""
    case_dir.mkdir()
    model = {**template, "inference_param": {"sample_every": 1},
             "model_param": {**template["model_param"], "global_batch_size": 1,
                             "seq_len": prompt + 35, "decode_len": 35}}
    model_path = case_dir / "model.yaml"
    model_path.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
    with (case_dir / "simulator.log").open("w", encoding="utf-8") as log:
        with chdir(case_dir), redirect_stdout(log), redirect_stderr(log):
            hardware = config.parse_config(hardware_path, "hardware")
            model_config = config.parse_config(model_path, "LLM")
            config.validate_configs(hardware, model_config)
            simulation = TimeCalculationLLMInference(hardware, model_config, "LLM", output_dir=case_dir / "output/LLM")
            _, _, samples = simulation.calc_decode_time()
    if [s.current_seq_len for s in samples] != list(range(prompt + 1, prompt + 36)):
        raise ValueError(f"Unexpected sampled context lengths for prompt {prompt}")
    measured = [1000 * sample.execution_time for sample in samples[5:]]
    return {"prompt": prompt, "published_ms": CHEN[prompt], "sim_ms": median(measured),
            "first_measured_key_length": prompt + 6, "measured_steps_ms": measured}


def llada_template(rounds):
    model = yaml.safe_load(DIFFUSION_MODEL.read_text(encoding="utf-8"))
    model["model_param"].update(intermediate_size=12288, vocab_size=126464)
    model["model_param"]["attention"].update(attention_type="mha", kv_heads=32)
    model["project_param"]["block_diffusion"].update(block_size=32, refine_rounds=rounds,
                                                     separate_commit_pass=True)
    return model


def comparison_tables(results):
    lines = ["# Published-data comparisons", "", "All simulator cases use the course A100.",
             "Signed error is 100 × (simulated / published − 1).", "",
             "## Chen · Table 9", "", "Median single-token decode latency at batch 1.", "",
             "| Prompt | Published ms | Modeled ms | Error |", "| ---: | ---: | ---: | ---: |"]
    for r in results["chen"]:
        error = 100 * (r["sim_ms"] / r["published_ms"] - 1)
        lines.append(f"| {r['prompt']} | {r['published_ms']:.2f} | {r['sim_ms']:.2f} | {error:+.1f}% |")
    lines.extend(["", "## Kim et al. · Figure 5", "", "Aggregate output tokens/s. Published chart readings are approximate.",
                  "", "| Batch | Refinements | Published | Modeled decode | Modeled with prefill |",
                  "| ---: | ---: | ---: | ---: | ---: |"])
    for r in results["kim"]:
        lines.append(f"| {r['batch']} | {r['rounds']} | ≈{r['published_tps_approx']} | "
                     f"{r['decode_tps']:.1f} | {r['total_tps']:.1f} |")
    lines.extend(["", "## Kim et al. · Figure 4b", "", "2,048-token prompt and 128 output tokens.",
                  "", "| Batch | Observed | Modeled | Modeled peak (GiB) |", "| ---: | --- | --- | ---: |"])
    for r in results["kim_capacity"]:
        lines.append(f"| {r['batch']} | {r['published']} | {r['simulated']} | {r['peak_gib']:.2f} |")
    lines.extend(["", "## Nie et al. · Table 11", "",
                  "Cached AR. Errors here treat the paper’s GB as decimal. The simulator records binary GiB.", "",
                  "| Prompt | Output | Published GB | Modeled GiB | Modeled GB | Error |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: |"])
    for r in results["nie"]:
        error = 100 * (r["sim_decimal_gb"] / r["published_gb"] - 1)
        lines.append(f"| {r['prompt']} | {r['output']} | {r['published_gb']:.2f} | {r['sim_gib']:.2f} | "
                     f"{r['sim_decimal_gb']:.2f} | {error:+.1f}% |")
    lines.extend(["", "Chen reports PyTorch SDPA wall time. Rapid-LLM prices analytical forward calls.",
                  "Kim uses FP16 DualCache. Rapid-LLM uses BF16 and caches the committed prefix.",
                  "Figure 5 leaves its timing boundary and device unspecified. Section 3.5 identifies the A100 for Figure 4.",
                  "Nie uses Llama 3 and labels memory as GB without a byte divisor or allocator metric. Rapid-LLM uses the Llama 3.1 shape.",
                  "", "[Chen, Table 9](https://arxiv.org/html/2605.30571v1#A2) · "
                  "[Kim et al., Figures 4–5](https://arxiv.org/pdf/2510.04146v2) · "
                  "[Nie et al., Table 11](https://arxiv.org/pdf/2502.09992#page=27)"])
    return "\n".join(lines) + "\n"


def plot_results(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 2, figsize=(10.2, 7.4), layout="constrained")
    axes = panels.ravel()
    paper_color, model_color = "#933c28", "#136780"

    def series(ax, x, y, label, color, style):
        ax.plot(x, y, style, color=color, label=label, lw=2, ms=6)

    ax = axes[0]
    rows = results["chen"]
    x = [r["prompt"] for r in rows]
    series(ax, x, [r["published_ms"] for r in rows], "Chen, Table 9", paper_color, "o-")
    series(ax, x, [r["sim_ms"] for r in rows], "Rapid-LLM", model_color, "s--")
    ax.set(xscale="log", xticks=x, xticklabels=["2k", "4k", "8k", "16k"],
           xlabel="Initial context (tokens)", ylabel="Median decode latency (ms/token)",
           title="Cached AR latency")

    ax.minorticks_off()

    ax = axes[1]
    rows = results["kim"]
    for key, label, color, style in [
        ("published_tps_approx", "Kim, Fig. 5 (approx.)", paper_color, "o-"),
        ("total_tps", "Rapid-LLM, incl. prefill", model_color, "s--"),
        ("decode_tps", "Rapid-LLM, decode", "#535c65", "^:"),
    ]:
        by_case = {(r["batch"], r["rounds"]): r[key] for r in rows}
        series(ax, [1, 16], [by_case[b, 4] / by_case[b, 8] for b in (1, 16)], label, color, style)
    ax.set(xticks=[1, 16], xlabel="Batch (sequences)", ylabel="Throughput at R=4 / R=8",
           title="Halving diffusion refinements", ylim=(1, 2.15))

    ax = axes[2]
    rows = [r for r in results["nie"] if r["prompt"] == 512]
    x = [r["output"] for r in rows]
    series(ax, x, [r["published_gb"] for r in rows], "Nie, Table 11", paper_color, "o-")
    series(ax, x, [r["sim_decimal_gb"] for r in rows], "Rapid-LLM", model_color, "s--")
    ax.set(xticks=x, xlabel="Output tokens (512-token prompt)", ylabel="Memory (assuming decimal GB)",
           title="Cached AR memory")
    ax = axes[3]
    capacity_cases = results["kim_capacity"]
    x = list(range(len(capacity_cases)))
    peaks = [r["peak_gib"] for r in capacity_cases]
    bars = ax.bar(x, peaks, color=model_color, width=0.48, label="Modeled peak")
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.axhline(capacity_cases[0]["case"]["memory_gib_per_gpu"]["capacity"],
               color="#535c65", ls=":", label="Modeled capacity")
    ax.set(xticks=x, xticklabels=[f"Batch {r['batch']}\nPaper: {r['published']}" for r in capacity_cases],
           ylim=(0, 96), ylabel="Memory (GiB)", title="Diffusion capacity · Kim, Fig. 4b")
    for ax in axes:
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_comparisons(run_dir):
    run_dir.mkdir(parents=True)
    hw = run_dir / "hardware.yaml"
    hw.write_bytes(HARDWARE.read_bytes())
    ar = yaml.safe_load(AR_MODEL.read_text(encoding="utf-8"))
    results = {"python": python_version(), "chen": [], "kim": [], "kim_capacity": [], "nie": []}
    for prompt in CHEN:
        results["chen"].append(chen_steps(run_dir / f"chen-s{prompt}", hw, prompt, ar))
    for (batch, rounds), measured in KIM.items():
        case = run_case(run_dir / f"kim-b{batch}-r{rounds}", hw, llada_template(rounds), batch, 512, 128)
        results["kim"].append({"batch": batch, "rounds": rounds, "published_tps_approx": measured,
                               "decode_tps": case["aggregate_decode_tokens_per_s"],
                               "total_tps": batch * 128 / case["timing"]["total_inference_time"],
                               "case": case})
    # Kim Fig. 4b: the last measured point and the first OOM at a 2k prompt, K=128.
    for batch, observed in ((16, "fits"), (32, "OOM")):
        case = run_case(run_dir / f"kim-capacity-b{batch}", hw, llada_template(32), batch, 2048, 128)
        memory = case["memory_gib_per_gpu"]
        results["kim_capacity"].append({"batch": batch, "published": observed,
                                        "simulated": "fits" if memory["headroom"] >= 0 else "OOM",
                                        "peak_gib": memory["maximum_peak"], "case": case})
    for (prompt, output), measured in NIE.items():
        case = run_case(run_dir / f"nie-s{prompt}-o{output}", hw, ar, 1, prompt, output)
        gib = case["memory_gib_per_gpu"]["maximum_peak"]
        results["nie"].append({"prompt": prompt, "output": output, "published_gb": measured,
                               "sim_gib": gib, "sim_decimal_gb": gib * 2**30 / 10**9, "case": case})
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_results(results, run_dir / "published_comparisons.png")
    (run_dir / "tables.md").write_text(comparison_tables(results), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/published_comparisons")
    args = parser.parse_args()
    run_dir = args.output_dir.resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_comparisons(run_dir)
    print(run_dir)


if __name__ == "__main__":
    main()
