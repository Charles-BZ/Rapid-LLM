"""Regenerate the Project 3 evaluation, case studies, and plots on one A100."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
from math import prod
from pathlib import Path
from platform import python_version
from shutil import copyfile

import yaml

import config
from inference_timing import TimeCalculationLLMInference
from llm_util import process_decode_gemm_shapes


ROOT = Path(__file__).resolve().parent
HARDWARE = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
MODELS = ROOT / "configs/model-config/course_project"
AR_MODEL = MODELS / "Llama3.1-8B_inf.yaml"
DIFFUSION_MODEL = MODELS / "Llama3.1-8B_block_diffusion.yaml"
FIXED_WORKLOADS = [(batch, 512, output) for batch in (1, 16, 64) for output in (128, 256)]
BATCH_CROSSOVER = [(batch, 512, 128) for batch in (1, 16, 24, 32, 48, 64)]
PROMPT_LENGTH = [(batch, prompt, 128) for batch in (1, 16) for prompt in (512, 2048, 8192)]
SCHEDULE_WORKLOADS = sorted({*BATCH_CROSSOVER, (8, 512, 128)})
SCHEDULES = [
    (block_size, rounds)
    for block_size in (4, 8, 16, 32)
    for rounds in (2, 4, 8)
    if rounds < block_size
]


def case_name(batch, prompt, output):
    return f"b{batch}-s{prompt}-o{output}"


def ar_decode_gemm_flops(simulation, batch, prompt, output):
    """Count dense AR decode GEMMs across all steps of one batch."""
    if simulation.use_moe or simulation.attention_type not in {"mha", "gqa"}:
        raise ValueError("Project 3 AR FLOP accounting requires dense MHA or GQA")

    layer_gemms = ("qkv_proj", "attention_score", "attention_output", "output_proj", "ffn1", "ffn2")
    total = 0
    for key_tokens in range(prompt + 1, prompt + output + 1):
        shapes = process_decode_gemm_shapes(
            simulation,
            batch_size=batch,
            current_seq_len=key_tokens,
            d_model=simulation.hidden_dim,
            num_heads=simulation.num_heads,
            kv_heads=simulation.kv_heads,
            intermediate_size=simulation.intermediate_size,
            vocab_size=simulation.vocab_size,
            model_type=simulation.model_type,
            query_tokens=1,
        )
        total += 2 * simulation.num_layers * sum(prod(shapes[name]) for name in layer_gemms)
        if not simulation.disable_embedding_unembedding:
            # The flattened arithmetic shape includes every batch row in the vocabulary projection.
            total += 2 * prod(shapes["linear"])
    return total


def run_case(case_dir, hardware_path, template, batch, prompt, output):
    case_dir.mkdir(parents=True)
    model_path = case_dir / "model.yaml"
    model = {
        **template,
        "model_param": {
            **template["model_param"],
            "global_batch_size": batch,
            "seq_len": prompt + output,
            "decode_len": output,
        },
    }
    model_path.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")

    log_path = case_dir / "simulator.log"
    simulator_output = case_dir / "output/LLM"
    try:
        with log_path.open("w", encoding="utf-8") as log:
            with chdir(case_dir), redirect_stdout(log), redirect_stderr(log):
                hardware = config.parse_config(hardware_path, "hardware")
                model_config = config.parse_config(model_path, "LLM")
                config.validate_configs(hardware, model_config)
                simulation = TimeCalculationLLMInference(hardware, model_config, "LLM", output_dir=simulator_output)
                timing = simulation.calc_total_inference_time()
                diffusion = timing.get("block_diffusion")
                decode_gemm_flops = (
                    diffusion["decode_gemm_flops"]
                    if diffusion is not None
                    else ar_decode_gemm_flops(simulation, batch, prompt, output)
                )
    except Exception as error:
        raise RuntimeError(f"Simulation failed for {case_dir}. See {log_path}") from error

    return {
        "backend": simulation.execution_mode.value,
        "prefill_calls": int(prompt > 0),
        "decode_calls": diffusion["decode_calls"] if diffusion else output,
        "aggregate_decode_tokens_per_s": batch * output / timing["decode_time"] if output else 0.0,
        "decode_gemm_flops": decode_gemm_flops,
        "timing": timing,
        "memory_gib_per_gpu": {
            "prefill_peak": simulation.prefill_peak_gb,
            "decode_peak": simulation.decode_peak_gb,
            "maximum_peak": simulation.memory_peak_gb,
            "capacity": simulation.memory_capacity_per_device_gb,
            "headroom": simulation.memory_headroom_gb,
        },
    }


def run_pair(run_dir, hardware_path, templates, workload):
    batch, prompt, output = workload
    case = {"batch": batch, "prompt_tokens": prompt, "output_tokens": output}
    for mode, template in templates.items():
        case[mode] = run_archived_case(run_dir, hardware_path, template, workload, mode)
    return case


def run_archived_case(run_dir, hardware_path, template, workload, mode):
    name = case_name(*workload)
    relative_dir = Path("cases") / name / mode
    print(f"Running {name} {mode}", flush=True)
    return {
        "directory": relative_dir.as_posix(),
        **run_case(run_dir / relative_dir, hardware_path, template, *workload),
    }


def run_schedule_sweep(run_dir, hardware_path, templates, existing_cases, workers):
    options = templates["diffusion"]["project_param"]
    default = options["block_diffusion"]
    sweep_templates = {"ar": templates["ar"]}
    schedules = []
    for block_size, rounds in SCHEDULES:
        name = f"b{block_size}-r{rounds}"
        schedule = {**default, "block_size": block_size, "refine_rounds": rounds}
        schedules.append({"id": name, **schedule})
        sweep_templates[name] = {
            **templates["diffusion"],
            "project_param": {**options, "block_diffusion": schedule},
        }

    records = {}
    jobs = {}
    default_name = f"b{default['block_size']}-r{default['refine_rounds']}"
    for workload in SCHEDULE_WORKLOADS:
        existing = existing_cases.get(workload)
        if existing is not None:
            records[workload, "ar"] = existing["ar"]
            records[workload, default_name] = existing["diffusion"]
        for name, template in sweep_templates.items():
            if (workload, name) not in records:
                mode = "ar" if name == "ar" else f"diffusion-{name}"
                jobs[workload, name] = (run_dir, hardware_path, template, workload, mode)

    if workers == 1:
        for key, args in jobs.items():
            records[key] = run_archived_case(*args)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {key: pool.submit(run_archived_case, *args) for key, args in jobs.items()}
            for key, future in futures.items():
                records[key] = future.result()

    workloads = [
        {
            "batch": batch,
            "prompt_tokens": prompt,
            "output_tokens": output,
            "ar": records[(batch, prompt, output), "ar"],
            "diffusion": {
                schedule["id"]: records[(batch, prompt, output), schedule["id"]]
                for schedule in schedules
            },
        }
        for batch, prompt, output in SCHEDULE_WORKLOADS
    ]
    return {"schedules": schedules, "workloads": workloads, "crossovers": schedule_crossovers(workloads, schedules)}


def schedule_crossovers(workloads, schedules):
    """Bracket each observed transition from diffusion faster to AR as fast or faster."""
    results = []
    for schedule in schedules:
        name = schedule["id"]
        winners = {"diffusion": [], "ar": [], "tie": [], "infeasible": []}
        catchup_brackets = []
        previous = None
        for case in workloads:
            batch = case["batch"]
            ar, diffusion = case["ar"], case["diffusion"][name]
            memories = [record["memory_gib_per_gpu"] for record in (ar, diffusion)]
            ar_time, diffusion_time = (record["timing"]["decode_time"] for record in (ar, diffusion))
            if any(memory["maximum_peak"] > memory["capacity"] for memory in memories):
                winners["infeasible"].append(batch)
                previous = None
                continue
            if diffusion_time < ar_time:
                winner = "diffusion"
            elif ar_time < diffusion_time:
                winner = "ar"
            else:
                winner = "tie"
            winners[winner].append(batch)
            if previous is not None and winner != "diffusion":
                catchup_brackets.append([previous, batch])
            previous = batch if winner == "diffusion" else None
        results.append({"schedule": name, "catchup_brackets": catchup_brackets, **winners})
    return results


def schedule_table(sweep):
    first = sweep["workloads"][0]
    batches = ", ".join(str(case["batch"]) for case in sweep["workloads"])
    lines = [
        "## Block size and refinement sweep",
        "",
        f"Prompt {first['prompt_tokens']}, output {first['output_tokens']}, batches {batches}. "
        "Every diffusion schedule adds one KV-commit pass per block.",
        "Pairs read AR / diffusion. AR is shared across schedules at each batch.",
        "Crossover brackets use adjacent sampled batches that fit in both modes and compare full-precision decode seconds. "
        "A dash indicates no observed diffusion-to-AR transition.",
        "",
        "[Latency, throughput, and peak memory](plots/schedule_metrics.png) · [Decode crossover](plots/schedule_crossovers.png)",
        "",
        "| Schedule | Diffusion faster at batch | AR faster at batch | Exact tie at batch | Infeasible batch | AR catch-up bracket |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for result in sweep["crossovers"]:
        columns = [", ".join(map(str, result[key])) or "—" for key in ("diffusion", "ar", "tie", "infeasible")]
        brackets = ", ".join(f"{low}–{high}" for low, high in result["catchup_brackets"]) or "—"
        lines.append("| " + " | ".join([result["schedule"], *columns, brackets]) + " |")

    lines.extend([
        "",
        "| Schedule | Batch | Decode calls | Decode (s) | Total (s) | Decode tok/s | Decode peak (GiB) | Overall peak (GiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for schedule in sweep["schedules"]:
        name = schedule["id"]
        for case in sweep["workloads"]:
            pair = (case["ar"], case["diffusion"][name])
            calls = " / ".join(str(record["decode_calls"]) for record in pair)
            latency = [
                " / ".join(f"{record['timing'][key]:.4f}" for record in pair)
                for key in ("decode_time", "total_inference_time")
            ]
            throughput = " / ".join(f"{record['aggregate_decode_tokens_per_s']:.2f}" for record in pair)
            memory = [record["memory_gib_per_gpu"] for record in pair]
            decode_peak = " / ".join(f"{entry['decode_peak']:.2f}" for entry in memory)
            overall_peak = " / ".join(
                f"{entry['maximum_peak']:.2f}" + (" (infeasible)" if entry["maximum_peak"] > entry["capacity"] else "")
                for entry in memory
            )
            row = [name, str(case["batch"]), calls, *latency, throughput, decode_peak, overall_peak]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def decode_work_columns(ar, diffusion):
    ar_flops, diffusion_flops = ar["decode_gemm_flops"], diffusion["decode_gemm_flops"]
    return f"{ar_flops / 10**12:.2f} / {diffusion_flops / 10**12:.2f}", f"{diffusion_flops / ar_flops:.2f}x"


def comparison_table(cases, schedule):
    lines = [
        "# Project 3 fixed evaluation",
        "",
        "Llama-3.1-8B on one A100 80 GB, BF16.",
        f"Diffusion uses block size {schedule['block_size']} and {schedule['refine_rounds']} refinements.",
        f"Separate KV commit pass: {schedule['separate_commit_pass']}.",
        "Paired entries read AR / diffusion. Calls and throughput cover decode. Peak memory is over prefill and decode.",
        "GEMM work covers one full batch of decode and excludes prefill and pointwise operations.",
        "The AR FLOP count includes all vocabulary projection rows. AR latency uses the stock timing path.",
        "",
        "| Batch | Prompt | Output | Prefill (s) | Decode (s) | Total (s) | Decode speedup |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    latency_keys = ("prefill_time", "decode_time", "total_inference_time")
    for case in cases:
        ar, diffusion = case["ar"]["timing"], case["diffusion"]["timing"]
        latencies = " | ".join(f"{ar[key]:.4f} / {diffusion[key]:.4f}" for key in latency_keys)
        speedup = ar["decode_time"] / diffusion["decode_time"]
        lines.append(
            f"| {case['batch']} | {case['prompt_tokens']} | {case['output_tokens']} | {latencies} | {speedup:.2f}x |"
        )

    lines.extend([
        "",
        "| Batch | Output | Decode calls | Output tok/s | Peak per GPU (GiB) | Decode GEMM work (TFLOP) | FLOP ratio (diffusion / AR) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for case in cases:
        ar, diffusion = case["ar"], case["diffusion"]
        work, ratio = decode_work_columns(ar, diffusion)
        lines.append(
            f"| {case['batch']} | {case['output_tokens']} | {ar['decode_calls']} / {diffusion['decode_calls']} | "
            f"{ar['aggregate_decode_tokens_per_s']:.2f} / {diffusion['aggregate_decode_tokens_per_s']:.2f} | "
            f"{ar['memory_gib_per_gpu']['maximum_peak']:.2f} / {diffusion['memory_gib_per_gpu']['maximum_peak']:.2f} | "
            f"{work} | {ratio} |"
        )
    return "\n".join(lines) + "\n"


def study_table(title, cases):
    lines = [
        f"## {title}",
        "",
        "Paired entries read AR / diffusion. Speedup is AR time divided by diffusion time.",
        "",
        "| Batch | Prompt | Prefill (s) | Decode (s) | Total (s) | Decode speedup | Decode tok/s | Decode peak (GiB) | Overall peak (GiB) | Decode GEMM work (TFLOP) | FLOP ratio (diffusion / AR) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in cases:
        ar, diffusion = case["ar"], case["diffusion"]
        ar_memory, diffusion_memory = ar["memory_gib_per_gpu"], diffusion["memory_gib_per_gpu"]
        latency = [
            f"{ar['timing'][key]:.4f} / {diffusion['timing'][key]:.4f}"
            for key in ("prefill_time", "decode_time", "total_inference_time")
        ]
        speedup = ar["timing"]["decode_time"] / diffusion["timing"]["decode_time"]
        rates = f"{ar['aggregate_decode_tokens_per_s']:.2f} / {diffusion['aggregate_decode_tokens_per_s']:.2f}"
        decode_peak = f"{ar_memory['decode_peak']:.2f} / {diffusion_memory['decode_peak']:.2f}"
        overall_peaks = []
        for memory in (ar_memory, diffusion_memory):
            peak = f"{memory['maximum_peak']:.2f}"
            if memory['maximum_peak'] > memory['capacity']:
                peak += " (infeasible)"
            overall_peaks.append(peak)
        row = [str(case["batch"]), str(case["prompt_tokens"]), *latency, f"{speedup:.2f}x",
               rates, decode_peak, " / ".join(overall_peaks), *decode_work_columns(ar, diffusion)]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output/project3_evaluation",
        help="Parent directory for the timestamped evaluation run.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--fixed-only", action="store_true", help="Run only the six required pairs.")
    selection.add_argument("--schedule-only", action="store_true", help="Run only the block size and refinement study.")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel simulation workers for the schedule study.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    full_evaluation = not (args.fixed_only or args.schedule_only)
    if not args.fixed_only:
        from plot_project3 import plot_schedule_sweep, plot_studies

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir.expanduser().resolve() / stamp
    run_dir.mkdir(parents=True)
    hardware_path = run_dir / "hardware.yaml"
    copyfile(HARDWARE, hardware_path)
    print(f"Evaluation outputs: {run_dir}", flush=True)

    ar_template = yaml.safe_load(AR_MODEL.read_text(encoding="utf-8"))
    diffusion_options = yaml.safe_load(DIFFUSION_MODEL.read_text(encoding="utf-8"))["project_param"]
    templates = {"ar": ar_template, "diffusion": {**ar_template, "project_param": diffusion_options}}

    studies = {} if args.schedule_only else {"fixed": FIXED_WORKLOADS}
    if full_evaluation:
        studies.update(batch_crossover=BATCH_CROSSOVER, prompt_length=PROMPT_LENGTH)
    workloads = list(dict.fromkeys(workload for study in studies.values() for workload in study))
    cases = {workload: run_pair(run_dir, hardware_path, templates, workload) for workload in workloads}

    schedule = diffusion_options["block_diffusion"]
    results = {
        "python_version": python_version(),
        "hardware_yaml": "hardware.yaml",
        "diffusion_options": schedule,
        "cases": [cases[workload] for workload in workloads],
    }
    if args.schedule_only:
        summary = "# Project 3 evaluation\n"
    else:
        summary = comparison_table([cases[workload] for workload in FIXED_WORKLOADS], schedule)
    if full_evaluation:
        results["studies"] = {
            name: [case_name(*workload) for workload in study] for name, study in studies.items()
        }
        batch_cases = [cases[workload] for workload in BATCH_CROSSOVER]
        prompt_cases = [cases[workload] for workload in PROMPT_LENGTH]
        summary = summary.replace("# Project 3 fixed evaluation", "# Project 3 evaluation\n\n## Fixed evaluation", 1)
        summary += "\nAll supplementary pairs use 128 output tokens per sequence.\n"
        summary += "\n" + study_table("Batch crossover", batch_cases)
        summary += "\n[Batch crossover figure](plots/batch_crossover.png)\n"
        summary += "\n" + study_table("Prompt-length sweep", prompt_cases)
        summary += "\n[Prompt-length figure](plots/prompt_length.png)\n"
    if not args.fixed_only:
        sweep = run_schedule_sweep(run_dir, hardware_path, templates, cases, args.jobs)
        results["schedule_sweep"] = sweep
        summary += "\n" + schedule_table(sweep)
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (run_dir / "summary.md").write_text(summary, encoding="utf-8")
    if full_evaluation:
        plot_studies(run_dir, batch_cases, prompt_cases, schedule)
    if not args.fixed_only:
        plot_schedule_sweep(run_dir, sweep)
    if full_evaluation:
        from compare_published import run_comparisons

        print("Running published-data comparisons", flush=True)
        run_comparisons(run_dir / "published")
        with (run_dir / "summary.md").open("a", encoding="utf-8") as handle:
            handle.write("\n[Published-data comparisons](published/tables.md) · "
                         "[Validation figure](published/published_comparisons.png)\n")
    print(f"Evaluation complete. See {run_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
