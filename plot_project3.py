"""Render presentation figures from Project 3's paired simulation records."""

from itertools import cycle
from math import isnan
import os
from pathlib import Path
from tempfile import gettempdir

# Keep Matplotlib's font cache writable during headless runs.
os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "rapid-project3-matplotlib"))

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator


AR_COLOR = "#245B93"
DIFFUSION_COLOR = "#C35F24"
GRID_COLOR = "#DFE5EB"


def fits(record):
    memory = record["memory_gib_per_gpu"]
    return memory["maximum_peak"] <= memory["capacity"]


def speedup(case, time_key):
    ar, diffusion = case["ar"], case["diffusion"]
    if fits(ar) and fits(diffusion):
        return ar["timing"][time_key] / diffusion["timing"][time_key]
    return float("nan")


def style_axis(axis, xlabel, ylabel):
    axis.set(xlabel=xlabel, ylabel=ylabel, axisbelow=True)
    axis.grid(axis="y", color=GRID_COLOR)
    axis.spines[["top", "right"]].set_visible(False)


def plot_batch_crossover(path, cases, subtitle):
    figure = Figure(figsize=(11.5, 4.3), layout="constrained")
    speedup_axis, throughput_axis = figure.subplots(1, 2)
    figure.suptitle("Modeled batch crossover on one A100", fontsize=15, fontweight="bold")
    figure.supxlabel(f"{subtitle} · 512-token prompt", fontsize=9, color="#52616F")
    batches = [case["batch"] for case in cases]

    ratios = [speedup(case, "decode_time") for case in cases]
    speedup_axis.axhline(1, color="#667482", linestyle="--", label="Equal decode time")
    speedup_axis.plot(batches, ratios, color=DIFFUSION_COLOR, marker="o", linewidth=2)
    for batch, ratio, case in zip(batches, ratios, cases):
        if fits(case["ar"]) and fits(case["diffusion"]):
            offset, alignment = (9, "bottom") if ratio >= 1 else (-8, "top")
            speedup_axis.annotate(f"{ratio:.2f}×", (batch, ratio), xytext=(0, offset),
                                  textcoords="offset points", ha="center", va=alignment, fontsize=9)
    speedup_axis.margins(x=0.08, y=0.18)
    speedup_axis.legend(loc="upper right", frameon=False)
    style_axis(speedup_axis, "Sequences per batch", "Decode speedup (AR / diffusion)")

    for mode, label, color, marker in (
        ("ar", "AR", AR_COLOR, "s"),
        ("diffusion", "Block diffusion", DIFFUSION_COLOR, "o"),
    ):
        rates = [
            case[mode]["aggregate_decode_tokens_per_s"] if fits(case[mode]) else float("nan")
            for case in cases
        ]
        throughput_axis.plot(batches, rates, color=color, marker=marker, linewidth=2, label=label)
    throughput_axis.set_ylim(bottom=0)
    throughput_axis.legend(loc="upper left", frameon=False)
    style_axis(throughput_axis, "Sequences per batch", "Aggregate decode throughput (tok/s)")
    for axis in (speedup_axis, throughput_axis):
        axis.set_xticks(batches)
    figure.savefig(path, dpi=180, facecolor="white")


def plot_prompt_length(path, cases, subtitle):
    figure = Figure(figsize=(10.2, 7.0), layout="constrained")
    batches = sorted({case["batch"] for case in cases})
    speedup_axes, memory_axes = figure.subplots(2, len(batches), sharex="col", sharey="row", squeeze=False)
    figure.suptitle("Modeled prompt-length sweep on one A100", fontsize=15, fontweight="bold")
    figure.supxlabel(subtitle, fontsize=9, color="#52616F")

    for batch, speedup_axis, memory_axis in zip(batches, speedup_axes, memory_axes):
        batch_cases = [case for case in cases if case["batch"] == batch]
        prompts = [case["prompt_tokens"] for case in batch_cases]
        speedup_axis.set_title(f"Batch {batch}")
        speedup_axis.axhline(1, color="#667482", linestyle="--")
        for key, label, color, marker in (
            ("decode_time", "Decode", DIFFUSION_COLOR, "o"),
            ("total_inference_time", "Prefill + decode", AR_COLOR, "s"),
        ):
            ratios = [speedup(case, key) for case in batch_cases]
            speedup_axis.plot(prompts, ratios, color=color, marker=marker, linewidth=2, label=label)
        style_axis(speedup_axis, "", "Speedup (AR / diffusion)" if batch == batches[0] else "")

        capacity = batch_cases[0]["ar"]["memory_gib_per_gpu"]["capacity"]
        memory_axis.axhline(capacity, color="#667482", linestyle=":", label=f"{capacity:g} GiB capacity")
        for mode, label, color, marker in (
            ("ar", "AR", AR_COLOR, "s"),
            ("diffusion", "Diffusion", DIFFUSION_COLOR, "o"),
        ):
            for key, phase, line, fill in (
                ("maximum_peak", "overall", "-", color),
                ("decode_peak", "decode", "--", "white"),
            ):
                peaks = [case[mode]["memory_gib_per_gpu"][key] for case in batch_cases]
                memory_axis.plot(prompts, peaks, color=color, marker=marker, markerfacecolor=fill,
                                 linestyle=line, linewidth=1.6, label=f"{label} {phase}")
        memory_axis.set_ylim(bottom=0)
        style_axis(memory_axis, "Prompt tokens per sequence", "Modeled GPU peak (GiB)" if batch == batches[0] else "")

        for axis in (speedup_axis, memory_axis):
            axis.set_xscale("log", base=2)
            axis.set_xticks(prompts, [f"{prompt:,}" for prompt in prompts])
            axis.minorticks_off()

    speedup_axes[0].legend(loc="best", facecolor="white", edgecolor="none")
    memory_axes[0].legend(loc="center left", frameon=False, ncols=2, fontsize=8)
    figure.savefig(path, dpi=180, facecolor="white")


def plot_studies(run_dir, batch_cases, prompt_cases, schedule):
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    commit = "separate KV commit" if schedule["separate_commit_pass"] else "within-budget KV commit"
    subtitle = (
        f"Llama-3.1-8B BF16 · {batch_cases[0]['output_tokens']} output tokens · "
        f"block {schedule['block_size']}, {schedule['refine_rounds']} refinements + {commit}"
    )
    plot_batch_crossover(plot_dir / "batch_crossover.png", batch_cases, subtitle)
    plot_prompt_length(plot_dir / "prompt_length.png", prompt_cases, subtitle)


def plot_schedule_metrics(path, workloads, schedules, subtitle):
    figure = Figure(figsize=(14, 8), layout="constrained")
    grid = figure.add_gridspec(2, 6)
    latency_axis = figure.add_subplot(grid[0, :2])
    total_axis = figure.add_subplot(grid[0, 2:4])
    throughput_axis = figure.add_subplot(grid[0, 4:])
    overall_peak_axis = figure.add_subplot(grid[1, :3])
    decode_peak_axis = figure.add_subplot(grid[1, 3:])
    figure.suptitle(f"Block size and refinement trade-offs\n{subtitle}", fontsize=15, fontweight="bold")
    colors = ("#0072B2", "#D55E00", "#009E73", "#A43E82", "#454545", "#7755AF", "#9A6E00")
    legend_handles = [
        Line2D([], [], color="#46505C", marker="o", label="Diffusion"),
        Line2D([], [], color="#46505C", linestyle="--", label="AR"),
    ]
    positions = range(len(schedules))
    batches = list(zip(workloads, cycle(colors)))
    legend_handles.extend(
        Line2D([], [], color=color, linewidth=3, label=f"Batch {case['batch']}") for case, color in batches
    )
    panels = (
        (latency_axis, "Decode latency (s)", lambda run: run["timing"]["decode_time"], True),
        (total_axis, "Prefill + decode latency (s)", lambda run: run["timing"]["total_inference_time"], True),
        (throughput_axis, "Aggregate decode throughput (tok/s)", lambda run: run["aggregate_decode_tokens_per_s"], True),
        (overall_peak_axis, "Overall peak per GPU (GiB)", lambda run: run["memory_gib_per_gpu"]["maximum_peak"], False),
        (decode_peak_axis, "Decode peak per GPU (GiB)", lambda run: run["memory_gib_per_gpu"]["decode_peak"], False),
    )
    labels = [f"{schedule['block_size']} / {schedule['refine_rounds']}" for schedule in schedules]
    for axis, label, metric, requires_fit in panels:
        style_axis(axis, "Block size / refinements", label)
        axis.set_xticks(positions, labels, fontsize=8)
        for case, color in batches:
            ar = case["ar"]
            diffusion = [case["diffusion"][schedule["id"]] for schedule in schedules]
            points = [metric(run) if not requires_fit or fits(run) else float("nan") for run in diffusion]
            axis.plot(positions, points, color=color, marker="o", markersize=4)
            if not requires_fit or fits(ar):
                axis.axhline(metric(ar), color=color, linestyle="--", alpha=0.65, linewidth=1)
    latency_axis.set_ylim(bottom=0)
    total_axis.set_ylim(bottom=0)
    throughput_axis.set_yscale("log")
    throughput_axis.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    throughput_axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    capacity = workloads[0]["ar"]["memory_gib_per_gpu"]["capacity"]
    if overall_peak_axis.get_ylim()[1] >= capacity:
        overall_peak_axis.axhline(capacity, color="#777777", linestyle=":")
        overall_peak_axis.text(0.02, capacity, f"{capacity:g} GiB capacity", transform=overall_peak_axis.get_yaxis_transform())
    figure.legend(handles=legend_handles, loc="outside lower center", ncols=5, frameon=False)
    figure.savefig(path, dpi=180, facecolor="white")


def plot_schedule_crossovers(path, workloads, schedules, subtitle):
    figure = Figure(figsize=(9, 6.8), layout="constrained")
    axis = figure.subplots()
    figure.suptitle(f"Decode speedup (AR time / diffusion time)\n{subtitle}", fontsize=15, fontweight="bold")
    ratios = [
        [speedup({"ar": case["ar"], "diffusion": case["diffusion"][schedule["id"]]}, "decode_time") for case in workloads]
        for schedule in schedules
    ]
    unavailable, ar_color, diffusion_color = "#E3E5E8", "#CFDFF7", "#F9D6B1"
    for row, values in enumerate(ratios):
        for column, ratio in enumerate(values):
            color, label = "white", f"{ratio:.2f}×"
            if isnan(ratio):
                color, label = unavailable, "Infeasible"
            elif ratio < 1:
                color = ar_color
            elif ratio > 1:
                color = diffusion_color
            axis.add_patch(Rectangle((column - 0.5, row - 0.5), 1, 1, facecolor=color, edgecolor="white"))
            axis.text(column, row, label, ha="center", va="center", color="#152131", fontsize=10)
    axis.set_xticks(range(len(workloads)), [str(case["batch"]) for case in workloads])
    axis.set_yticks(range(len(schedules)), [f"{s['block_size']} / {s['refine_rounds']}" for s in schedules])
    axis.set(xlabel="Sequences per batch", ylabel="Block size / refinements",
             xlim=(-0.5, len(workloads) - 0.5), ylim=(len(schedules) - 0.5, -0.5))
    axis.tick_params(length=0, pad=8)
    axis.spines[:].set_visible(False)
    handles = [
        Line2D([], [], color=color, linewidth=8, label=label)
        for color, label in ((ar_color, "AR faster"), (diffusion_color, "Diffusion faster"), (unavailable, "Infeasible"))
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(path, dpi=180, facecolor="white")


def plot_schedule_sweep(run_dir, sweep):
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    workloads, schedules = sweep["workloads"], sweep["schedules"]
    first = workloads[0]
    subtitle = f"A100 · Llama-3.1-8B BF16 · {first['prompt_tokens']} in / {first['output_tokens']} out · KV commit"
    plot_schedule_metrics(plot_dir / "schedule_metrics.png", workloads, schedules, subtitle)
    plot_schedule_crossovers(plot_dir / "schedule_crossovers.png", workloads, schedules, subtitle)
