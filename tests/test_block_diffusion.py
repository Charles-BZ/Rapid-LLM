from dataclasses import replace
from pathlib import Path
from shutil import rmtree
from tempfile import gettempdir
from uuid import uuid4

import pytest

import config
from inference_timing import TimeCalculationLLMInference
import llm_util
from memory_estimation import MemKind, MemoryEstimator
from reproduce import ar_decode_gemm_flops
from simulate_inference_graph import DecodeGraph


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def course_configs(monkeypatch):
    hw = config.parse_config(ROOT / 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml', 'hardware')
    model = config.parse_config(ROOT / 'configs/model-config/course_project/Llama3.1-8B_inf.yaml', 'LLM')
    # Regular directory creation inherits the writable temp directory's Windows ACLs.
    temp_root = Path(gettempdir()).resolve()
    work_dir = temp_root / f'rapid-block-test-{uuid4().hex}'
    work_dir.mkdir()
    try:
        with monkeypatch.context() as environment:
            environment.chdir(work_dir)
            environment.setenv('RAPID_VISUALIZE_GRAPHS', '0')
            yield hw, model
    finally:
        if work_dir.resolve().parent == temp_root:
            rmtree(work_dir)


def workload(model, schedule=None, *, prompt=7, output=9):
    model_params = replace(model.model_config, global_batch_size=2, seq_len=prompt + output, decode_len=output)
    project_params = {} if schedule is None else {'block_diffusion': schedule}
    return replace(model, model_config=model_params, project_param=project_params)


def test_ar_exact_sampling_visits_each_position_once(course_configs):
    hw, model = course_configs
    model = replace(workload(model, prompt=7, output=3),
                    inference_config=config.LLMInferenceConfig(sample_every=1))
    simulation = TimeCalculationLLMInference(hw, model, 'LLM')
    _, _, samples = simulation.calc_decode_time()
    assert [s.current_seq_len for s in samples] == [8, 9, 10]


def test_ar_decode_gemm_flops_include_every_head_row_and_key_length(course_configs):
    hw, model = course_configs
    simulation = TimeCalculationLLMInference(hw, workload(model, output=2), 'LLM')

    # Two sequences process four rows across two calls. Attention sees 8 and 9 keys.
    layer_projections = 2 * 4 * (4096 * 6144 + 4096 * 4096 + 3 * 4096 * 14336)
    layer_attention = 4 * 2 * 32 * 128 * (8 + 9)
    vocabulary = 2 * 4 * 4096 * 128256
    expected = 32 * (layer_projections + layer_attention) + vocabulary
    assert ar_decode_gemm_flops(simulation, batch=2, prompt=7, output=2) == expected
    assert ar_decode_gemm_flops(simulation, batch=2, prompt=7, output=0) == 0


def test_wider_gqa_decode_shapes_and_timing(course_configs, monkeypatch):
    hw, model = course_configs
    tc = TimeCalculationLLMInference(hw, model, 'LLM')
    shapes = llm_util.process_decode_gemm_shapes(
        tc, 2, 520, 4096, 32, 8, 14336, 128256, 'llama', query_tokens=8,
    )
    assert shapes['qkv_proj'] == (16, 4096, 6144)
    assert shapes['attention_score'] == (16, 32, 128, 520)
    assert shapes['attention_output'] == (16, 32, 520, 128)
    assert shapes['output_proj'] == (16, 4096, 4096)
    assert shapes['ffn1'] == (16, 4096, 28672)
    assert shapes['ffn2'] == (16, 14336, 4096)
    assert shapes['linear'] == (16, 4096, 128256)

    head_shapes = []
    price_head = tc.get_linear_softmax_f

    def capture_head(shape):
        head_shapes.append(shape)
        return price_head(shape)

    monkeypatch.setattr(tc, 'get_linear_softmax_f', capture_head)
    args = dict(batch_size=2, total_seq_len=520, use_moe_layer=False, gemm_shapes=shapes, query_tokens=8)
    timings, refinement = tc._build_decode_transformer_results(**args)
    _, commit = tc._build_decode_transformer_results(**args, include_output_head=False)
    assert head_shapes == [shapes['linear']]
    assert timings['attention'].forward.flops == 136_314_880
    assert refinement['linear_softmax_f'] > 0 and commit['linear_softmax_f'] == 0
    assert refinement['transformer_time_f'] == commit['transformer_time_f']


@pytest.mark.parametrize('separate_commit,expected_time', [(True, 60.0), (False, 18.0)])
def test_block_schedule_uses_exact_pass_counts_and_prefixes(course_configs, monkeypatch, separate_commit, expected_time):
    hw, model = course_configs
    model = workload(model, dict(block_size=4, refine_rounds=2, separate_commit_pass=separate_commit))
    tc = TimeCalculationLLMInference(hw, model, 'LLM')
    calls = []

    def price_step(self, *, step_id, total_seq_len, gemm_shapes, query_tokens, include_output_head=True):
        assert gemm_shapes['attention_score'][-1] == total_seq_len
        calls.append((step_id, query_tokens, total_seq_len, include_output_head))
        return float(query_tokens if include_output_head else total_seq_len), 0.0

    def price_prefill():
        tc.memory_peak_gb = 1.0
        return 1.0, 0.0

    monkeypatch.setattr(DecodeGraph, '_execute_decode_step', price_step)
    monkeypatch.setattr(tc, 'calc_time', price_prefill)
    result = tc.calc_total_inference_time()
    expected_blocks = [(0, 4, 11), (4, 4, 15), (8, 1, 16)]
    assert calls == [
        (*block, with_head) for block in expected_blocks
        for with_head in ((True, False) if separate_commit else (True,))
    ]
    assert result['decode_time'] == expected_time
    assert result['time_to_first_token'] == (20.0 if separate_commit else 9.0)
    assert result['block_diffusion']['decode_calls'] == 3 * (2 + separate_commit)
    assert result['block_diffusion']['aggregate_decode_tokens_per_s'] == pytest.approx(18 / expected_time)
    cache_bytes_per_position = 2 * 32 * 4096
    assert result['kv_cache_decode_fetch_bytes'] == (7 + 11 + 15) * (2 + separate_commit) * cache_bytes_per_position
    assert result['kv_cache_decode_store_bytes'] == 9 * cache_bytes_per_position
    assert result['block_diffusion']['final_kv_cache_bytes'] == 16 * cache_bytes_per_position


def test_diffusion_peak_prices_full_block_and_tail(course_configs, monkeypatch):
    hw, model = course_configs
    model = workload(model, dict(block_size=8, refine_rounds=4), output=9)
    tc = TimeCalculationLLMInference(hw, model, 'LLM', output_dir='timed')

    memory_cases = []
    build_memory = MemoryEstimator.build_memory_data

    def capture_decode_memory(estimator, **kwargs):
        data = build_memory(estimator, **kwargs)
        if kwargs.get('flash_attention') is False:
            memory_cases.append((kwargs['seq_len'], kwargs['kv_cache_tokens']))
            without_scores = build_memory(estimator, **(kwargs | {'flash_attention': True}))
            score_bytes = 2 * 32 * kwargs['seq_len'] * kwargs['kv_cache_tokens'] * 2
            assert data['transient_bytes_by_kind'][MemKind.ATTENTION] == (
                without_scores['transient_bytes_by_kind'][MemKind.ATTENTION] + score_bytes
            )
            assert data['kv_cache_bytes_per_layer'] == 2 * 4096 * kwargs['kv_cache_tokens']
        return data

    monkeypatch.setattr(MemoryEstimator, 'build_memory_data', capture_decode_memory)
    result = tc.calc_total_inference_time()
    memory_only = llm_util.estimate_inference_memory(hw, model, output_dir='memory')
    assert memory_cases == [(8, 15), (1, 16)] * 2
    assert memory_only['decode_peak_gb'] == tc.decode_peak_gb
    assert memory_only['max_peak_gb'] == tc.memory_peak_gb
    assert result['block_diffusion']['decode_calls'] == 10
    assert result['block_diffusion']['decode_gemm_flops'] > 0


def test_neutral_schedule_matches_stock_ar(course_configs):
    hw, base_model = course_configs
    neutral_model = workload(base_model, dict(block_size=1, refine_rounds=1))
    ar_model = workload(base_model)
    neutral = TimeCalculationLLMInference(hw, neutral_model, 'LLM', output_dir='neutral')
    ar = TimeCalculationLLMInference(hw, ar_model, 'LLM', output_dir='ar')
    assert neutral.calc_total_inference_time() == ar.calc_total_inference_time()
    assert neutral.memory_peak_gb == ar.memory_peak_gb


def test_prefill_only_diffusion_prices_zero_decode_calls(course_configs):
    hw, base_model = course_configs
    model = workload(base_model, dict(block_size=4, refine_rounds=2), output=0)
    tc = TimeCalculationLLMInference(hw, model, 'LLM')
    result = tc.calc_total_inference_time()
    assert result['decode_time'] == 0
    assert result['block_diffusion']['decode_calls'] == 0
    assert result['block_diffusion']['decode_gemm_flops'] == 0
    assert result['time_to_first_token'] == result['prefill_time']


@pytest.mark.parametrize('bad_spec,field', [
    ({'block_size': 0, 'refine_rounds': 4}, 'block_size'),
    ({'block_size': 8, 'refine_rounds': True}, 'refine_rounds'),
    ({'block_size': 8, 'refine_rounds': 4, 'separate_commit_pass': 1}, 'separate_commit_pass'),
])
def test_block_diffusion_config_rejects_bad_values(course_configs, bad_spec, field):
    hw, base_model = course_configs
    with pytest.raises(ValueError, match=field):
        config.validate_configs(hw, workload(base_model, bad_spec))
