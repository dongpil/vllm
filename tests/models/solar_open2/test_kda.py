# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.mamba.gdn import solar_gdn_linear_attn as solar_kda

pytestmark = pytest.mark.skip_global_cleanup


def _make_layer(warmup_tokens: int = 2048):
    return SimpleNamespace(
        local_num_heads=2,
        head_dim=4,
        _prefill_kernels_warmed_up=False,
        _kda_prefill_warmup_tokens=warmup_tokens,
        A_log=torch.ones(2, dtype=torch.float32),
        dt_bias=torch.ones(2, dtype=torch.float32),
        prefix="model.layers.0.self_attn",
        get_state_dtype=lambda: (None, torch.float32),
    )


def _warmup(layer, q_proj_states):
    solar_kda.SolarOpen2GatedDeltaNetAttention._warmup_prefill_kernels(
        layer, q_proj_states
    )


def test_kda_attention_op_is_a_graph_splitting_op():
    """The KDA op must split the piecewise graph.

    It reads `attn_metadata` from the forward context and writes the KDA
    caches, so capturing it inside a cudagraph segment freezes the metadata
    from capture time. The model then still produces fluent text while
    attending over the wrong state, which no cheap test would catch.
    """
    from vllm.config.compilation import CompilationConfig

    assert "vllm::solar_open2_kda_attention" in CompilationConfig._attention_ops


def test_kda_attention_op_registration_passes_opcheck(monkeypatch):
    """opcheck the custom op: schema and mutation annotations, fake impl.

    The op resolves its layer through the forward context, so a stub layer
    that mutates only the declared-mutable ``core_attn_out`` stands in for
    the engine.
    """
    from vllm import forward_context

    layer_name = "opcheck.kda"

    class _StubLayer:
        def _forward(
            self,
            *,
            q_proj_states,
            k_proj_states,
            v_proj_states,
            g1,
            beta,
            core_attn_out,
        ):
            core_attn_out.add_(1.0)

    ctx = forward_context.ForwardContext(
        no_compile_layers={layer_name: _StubLayer()},
        attn_metadata=None,
        slot_mapping=None,
    )
    monkeypatch.setattr(forward_context, "_forward_context", ctx)

    n, h, d = 4, 2, 8
    torch.library.opcheck(
        torch.ops.vllm.solar_open2_kda_attention.default,
        (
            torch.randn(n, h * d),
            torch.randn(n, h * d),
            torch.randn(n, h * d),
            torch.randn(1, n, h, d),
            torch.rand(1, n, h),
            torch.zeros(1, n, h, d),
            layer_name,
        ),
    )


def test_warmup_token_count_tracks_the_scheduler_batch_size():
    count = solar_kda._kda_warmup_token_count
    chunk = solar_kda.FLA_CHUNK_SIZE
    cap = solar_kda._KDA_WARMUP_MAX_TOKENS

    # Autotuning on a single chunk picks configs that lose ~20% on a real
    # prefill, so a realistic batch must not collapse back to one chunk.
    assert count(8192) == cap
    assert count(cap) == cap
    assert count(1024) == 1024
    assert count(chunk * 3 + 1) == chunk * 3
    assert cap % chunk == 0

    # An unknown batch size must not fall back to the one value measured to
    # select bad configs.
    assert count(None) == cap
    assert count(0) == cap

    # A genuinely tiny batch size is honoured, down to one runnable chunk.
    for tiny in (1, chunk - 1, chunk):
        assert count(tiny) == chunk


def test_warmup_runs_once_per_layer_at_the_configured_token_count(monkeypatch):
    calls = []

    def fake_kernel(**kwargs):
        calls.append((kwargs["q"].shape[1], kwargs["cu_seqlens"].tolist()))

    monkeypatch.setattr(solar_kda, "chunk_kda_with_fused_gate", fake_kernel)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    layer = _make_layer(warmup_tokens=1024)
    q_proj_states = torch.empty(1, dtype=torch.float32)
    _warmup(layer, q_proj_states)
    # Every profile step calls into the layer; only the first one warms.
    _warmup(layer, q_proj_states)

    assert calls == [(1024, [0, 1024])]


def test_failed_warmup_does_not_break_the_profile_run(monkeypatch):
    """A warmup failure costs performance, not the server.

    The first inference falls back to autotuning inside the forward pass.
    """

    def fail(**kwargs):
        raise RuntimeError("synthetic warmup failure")

    monkeypatch.setattr(solar_kda, "chunk_kda_with_fused_gate", fail)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    _warmup(_make_layer(), torch.empty(1, dtype=torch.float32))
