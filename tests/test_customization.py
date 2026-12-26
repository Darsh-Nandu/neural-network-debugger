"""Extension points: inputs, interventions, metrics, planes, architectures, results."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import nndbg
from nndbg import Add, Architecture, Inspector, InspectorConfig, Project, Replace, Scale, Zero
from nndbg.core.metrics import _METRICS
from nndbg.core.planes import unregister_plane


def tiny(kind: str):
    import transformers as tf

    torch.manual_seed(0)
    small = dict(vocab_size=50, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32)
    if kind == "llama":
        return tf.LlamaForCausalLM(tf.LlamaConfig(**small, num_key_value_heads=1)).eval()
    if kind == "gemma2":
        return tf.Gemma2ForCausalLM(tf.Gemma2Config(**small, num_key_value_heads=1, head_dim=8)).eval()
    if kind == "neox":
        return tf.GPTNeoXForCausalLM(tf.GPTNeoXConfig(**small)).eval()
    if kind == "bert":
        return tf.BertForMaskedLM(tf.BertConfig(**small)).eval()
    raise ValueError(kind)


@pytest.fixture
def ids():
    return torch.tensor([[3, 1, 4, 1, 5, 9]])


# ---------------------------------------------------------------- architectures
@pytest.mark.parametrize("kind", ["llama", "gemma2", "neox", "bert"])
def test_architecture_detection_finds_parts_that_run(kind, ids):
    ins = Inspector(tiny(kind), device="cpu")
    arch = ins.architecture
    assert arch.n_layers == 2 and arch.n_heads == 2
    names = [arch.block(0), arch.attn_name(0), arch.mlp_name(0), arch.head_out_name(0)]
    assert list(ins.activations(ids, names)) and all(n in ins.activations(ids, names) for n in names)


@pytest.mark.parametrize("kind", ["llama", "gemma2", "neox"])
def test_logit_lens_at_last_block_is_the_model_output(kind, ids):
    result = Inspector(tiny(kind), device="cpu").lens.logit(ids)
    assert result.kl[-1].abs().max() < 1e-5
    assert result.target_rank[-1, -1] == 0


def test_mlp_has_no_architecture_but_a_custom_one_can_be_given(mlp_inspector, tiny_mlp):
    with pytest.raises(RuntimeError, match="not a transformer"):
        _ = mlp_inspector.architecture
    ins = Inspector(tiny_mlp, device="cpu", architecture=Architecture(blocks=("fc1", "fc2")))
    assert ins.default_layers() == ["fc1", "fc2"]


def test_register_architecture_takes_priority(tiny_mlp):
    from nndbg.core.arch import unregister_architecture

    nndbg.register_architecture("mine", lambda m: Architecture(blocks=("fc1",)) if m is tiny_mlp else None)
    try:
        assert Inspector(tiny_mlp, device="cpu").default_layers() == ["fc1"]
    finally:
        unregister_architecture("mine")


# ---------------------------------------------------------------- inputs and batching
@pytest.mark.parametrize("pooling", ["last", "mean", "first", "max", "tokens"])
def test_batched_collection_matches_one_at_a_time(tiny_transformer, pooling):
    torch.manual_seed(0)
    data = [torch.randint(1, 100, (1, n)) for n in (5, 9, 3, 9, 7)]
    one = Inspector(tiny_transformer, device="cpu", config=InspectorConfig(batch_size=1))
    many = Inspector(tiny_transformer, device="cpu", config=InspectorConfig(batch_size=4))
    a, b = one.collect(data, pooling=pooling), many.collect(data, pooling=pooling)
    for name in a:
        assert len(a[name]) == (33 if pooling == "tokens" else 5)
        torch.testing.assert_close(a[name], b[name], atol=1e-5, rtol=1e-4)


def test_custom_pooling_and_dict_inputs(transformer_inspector, ids):
    batch = {"input_ids": ids, "attention_mask": torch.tensor([[1, 1, 1, 1, 0, 0]])}
    layer = "transformer.h.0"
    last = transformer_inspector.collect([batch], [layer])[layer]
    custom = transformer_inspector.collect([batch], [layer], pooling=lambda acts, mask: acts[:, 3])[layer]
    torch.testing.assert_close(last, custom)


def test_unusable_layer_is_explained(transformer_inspector, ids):
    with pytest.raises(ValueError, match="container"):
        transformer_inspector.collect([ids], ["transformer.h"])


def test_text_without_tokenizer_is_explained(transformer_inspector):
    with pytest.raises(ValueError, match="tokenizer"):
        transformer_inspector.logits("hello")


def test_default_layers_work_on_a_transformer(transformer_inspector, token_dataset):
    data = [(x, i % 2) for i, x in enumerate(token_dataset)]
    result = transformer_inspector.probing.fit(data, concept="c", control=True, standardize=True)
    assert result.layers == ["transformer.h.0", "transformer.h.1"]
    assert result.chance == 0.5 and len(result.control) == 2


# ---------------------------------------------------------------- the user's model is left alone
def test_training_mode_is_ignored_and_restored():
    model = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5), nn.Dropout(0.5))
    model.train()
    model[2].eval()
    ins = Inspector(model, device="cpu")
    x = torch.randn(1, 4)
    assert torch.equal(ins.logits(x), ins.logits(x))
    assert model.training and model[1].training and not model[2].training


def test_analyses_leave_no_parameter_gradients(transformer_inspector, ids):
    ins = transformer_inspector
    ins.attribution.gradcam(ids, layer="transformer.h.0")
    ins.attribution.integrated_gradients(ids, steps=4)
    ins.patching.attribution_patching(ids, ids + 1)
    assert all(p.grad is None for p in ins.model.parameters())


def test_gradient_methods_work_on_a_frozen_model(transformer_inspector, ids):
    transformer_inspector.model.requires_grad_(False)
    transformer_inspector.attribution.gradcam(ids, layer="transformer.h.0")
    transformer_inspector.patching.attribution_patching(ids, ids + 1)


def test_attention_backend_is_restored(transformer_inspector, ids):
    config = transformer_inspector.model.config
    before = config._attn_implementation
    transformer_inspector.attention.entropy(ids)
    assert before == "sdpa" and config._attn_implementation == before


# ---------------------------------------------------------------- interventions
def test_interventions_edit_only_the_selected_slice():
    x = torch.ones(2, 3, 4)
    out = Zero(positions=[-1], dims=[0, 1])(x)
    assert out[:, -1, :2].eq(0).all() and out.sum() == 24 - 4
    assert x.eq(1).all()
    assert Scale(3.0)(x).eq(3).all()
    assert Add(torch.ones(4), 2.0, positions=slice(0, 1))(x)[:, 0].eq(3).all()
    assert Replace(torch.zeros(4))(x).eq(0).all()
    assert Project(torch.zeros(4, 4), center=torch.full((4,), 5.0))(x).eq(5).all()
    with pytest.raises(IndexError):
        Zero(positions=[3])(x)


def test_intervene_accepts_functions_lists_and_inputs(transformer_inspector, ids):
    ins = transformer_inspector
    base = ins.logits(ids)
    with ins.intervene({"transformer.h.0": [lambda x: x * 2, Scale(0.5)]}):
        torch.testing.assert_close(ins.logits(ids), base)
    with ins.intervene({"lm_head": Zero(where="input")}):
        assert ins.logits(ids).abs().max() == 0
    assert torch.equal(ins.logits(ids), base)  # hooks are gone


def test_hooks_are_removed_after_an_error(transformer_inspector, ids):
    base = transformer_inspector.logits(ids)
    with pytest.raises(KeyError), transformer_inspector.intervene({"transformer.h.0": Zero(), "nope": Zero()}):
        pass
    assert torch.equal(transformer_inspector.logits(ids), base)


# ---------------------------------------------------------------- plugins
def test_custom_plane(tiny_mlp):
    class Mine:
        def __init__(self, inspector):
            self.inspector = inspector

    nndbg.register_plane("mine", Mine, "a test plane")
    try:
        ins = Inspector(tiny_mlp, device="cpu")
        assert ins.mine is ins.mine and ins.mine.inspector is ins and "mine" in dir(ins)
        ins.summary()
    finally:
        unregister_plane("mine")
    with pytest.raises(ValueError, match="already used"):
        nndbg.register_plane("probing", Mine)
    with pytest.raises(ValueError, match="already used"):
        nndbg.register_plane("collect", Mine)
    with pytest.raises(AttributeError):
        _ = Inspector(tiny_mlp, device="cpu").no_such_plane


def test_custom_metric(transformer_inspector, ids):
    @nndbg.register_metric("double_logit")
    def double(logits, ctx):
        return 2 * logits[:, ctx.target]

    try:
        a = transformer_inspector.patching.causal_trace(ids, ids + 1, metric="double_logit")
        b = transformer_inspector.patching.causal_trace(ids, ids + 1)
        torch.testing.assert_close(a.matrix, b.matrix, atol=1e-4, rtol=1e-3)
    finally:
        _METRICS.pop("double_logit")
    with pytest.raises(ValueError, match="Unknown metric"):
        transformer_inspector.patching.causal_trace(ids, ids + 1, metric="nope")


@pytest.mark.parametrize("suffix", [".json", ".pt"])
def test_results_round_trip(transformer_inspector, token_dataset, ids, tmp_path, suffix):
    ins = transformer_inspector
    for result in (
        ins.lens.logit(ids),
        ins.patching.causal_trace(ids, ids + 1),
        ins.neurons.stats(token_dataset, layer="transformer.h.0"),
        ins.steering.fit(token_dataset[:3], token_dataset[3:6], layer="transformer.h.0"),
    ):
        loaded = nndbg.load_result(result.save(tmp_path / f"r{suffix}"))
        assert type(loaded) is type(result)
        assert loaded.to_dict() == result.to_dict()
