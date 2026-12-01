"""Record or check the stock Project 3 autoregressive runs."""

import argparse
from contextlib import chdir, redirect_stdout
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from platform import python_version, system
import subprocess
import sys
from tempfile import gettempdir
from unittest.mock import patch
from uuid import uuid4

import yaml


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "configs/model-config/course_project/Llama3.1-8B_inf.yaml"
HARDWARE = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
BASELINE = ROOT / "baselines/project3_ar.json"
WORKLOADS = [
    (1, 1024, 1024),
    *[(batch, 512, output) for batch in (1, 16, 64) for output in (128, 256)],
]


def text_digest(path):
    """Hash the file text with platform-independent line endings."""
    return sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def capture_case(case_dir, batch, prompt, output):
    from inference_timing import TimeCalculationLLMInference
    from memory_estimation import MemoryEstimator
    from run_perf import run_LLM
    from util import flush_log_queue

    case_dir.mkdir()
    summary_dir = case_dir / "output/LLM"
    model_path = MODEL
    overrides = {}
    if (batch, prompt, output) != WORKLOADS[0]:
        overrides = {
            "global_batch_size": batch, "seq_len": prompt + output, "decode_len": output,
        }
        model_path = case_dir / "model.yaml"
        data = yaml.safe_load(MODEL.read_text(encoding="utf-8"))
        data["model_param"].update(overrides)
        model_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    phases = {}
    measured = {}
    simulate_peak = MemoryEstimator.simulate_peak
    calc_inference = TimeCalculationLLMInference.calc_total_inference_time

    def capture_peak(estimator, *args, **kwargs):
        elapsed, peak = simulate_peak(estimator, *args, **kwargs)
        phases[kwargs["filename"]] = peak
        return elapsed, peak

    def capture_inference(calc):
        metrics = calc_inference(calc)
        measured.update(
            backend=calc.execution_mode.value,
            sample_every=calc.model.inference_sample_every,
            inference_metrics=metrics,
            memory_gib_per_gpu={
                "prefill_peak": phases["memory_graph_prefill"],
                "final_decode_peak": phases["memory_graph_decode"],
                "maximum_peak": calc.memory_peak_gb,
                "capacity": calc.memory_capacity_per_device_gb,
                "headroom": calc.memory_headroom_gb,
            },
        )
        return metrics

    with (case_dir / "stdout.log").open("w", encoding="utf-8") as log:
        with (
            chdir(case_dir), redirect_stdout(log),
            patch.dict("os.environ", {"RAPID_MEM_ONLY": "0", "RAPID_VISUALIZE_GRAPHS": "0"}),
            patch.object(MemoryEstimator, "simulate_peak", capture_peak),
            patch.object(TimeCalculationLLMInference, "calc_total_inference_time", capture_inference),
        ):
            run_LLM(str(HARDWARE), str(model_path), str(summary_dir), "LLM")
            flush_log_queue()

    if measured["backend"] != "analytical" or measured["sample_every"] != -1:
        raise ValueError("Expected stock analytical execution and first/last decode sampling")
    return {
        "batch": batch, "prompt_tokens": prompt, "output_tokens": output,
        "prefill_calls": 1, "decode_calls": output,
        "model_param_overrides": overrides,
        **measured,
        "report_text_sha256": {
            name: text_digest(summary_dir / name)
            for name in ("LLM_inference_results.txt", "memory-summary/memory_capacity_comparison.txt")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="Write a new baseline JSON file.")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    inputs = {path.relative_to(ROOT).as_posix(): text_digest(path) for path in (MODEL, HARDWARE)}
    expected = None if args.record else json.loads(BASELINE.read_text(encoding="utf-8"))
    if expected is not None and inputs != expected["input_text_sha256"]:
        parser.error("The course model or hardware YAML differs from the recorded baseline.")

    work_dir = Path(gettempdir()) / f"rapid-project3-ar-{uuid4().hex}"
    work_dir.mkdir()
    print(f"Run outputs: {work_dir}", flush=True)
    cases = {}
    for batch, prompt, output in WORKLOADS:
        name = f"b{batch}-s{prompt}-o{output}"
        cases[name] = capture_case(work_dir / name, batch, prompt, output)
        print(f"Finished {name}", flush=True)

    if args.record:
        provenance = {
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "python": python_version(),
            "platform": system(),
            "packages": {name: version(name) for name in ("graphviz", "numpy", "pandas", "pyyaml")},
        }
        recorded = {"provenance": provenance, "input_text_sha256": inputs, "cases": cases}
        with args.record.open("x", encoding="utf-8") as handle:
            json.dump(recorded, handle, indent=2, allow_nan=False)
            handle.write("\n")
    else:
        for name, case in cases.items():
            if case != expected["cases"][name]:
                keys = [key for key in case if case[key] != expected["cases"][name].get(key)]
                print(f"{name} differs in: {', '.join(keys)}")
        if cases != expected["cases"]:
            return 1
        print(f"All {len(cases)} AR baselines match exactly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
