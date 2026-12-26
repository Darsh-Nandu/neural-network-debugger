"""Lens, steering and the newer patching and attribution behaviour."""
from __future__ import annotations

import pytest
import torch

from nndbg import Inspector, Replace

CLEAN = torch.tensor([[3, 1, 4, 1, 5, 9]])
CORRUPTED = torch.tensor([[3, 2, 4, 7, 5, 9]])
LAYER = "transformer.h.0"


# ---------------------------------------------------------------- patching
def test_patching_does_not_depend_on_batch_size(transformer_inspector):
    p = transformer_inspector.patching
    torch.testing.assert_close(
        p.causal_trace(CLEAN, CORRUPTED, batch_size=1).matrix, p.causal_trace(CLEAN, CORRUPTED, batch_size=5).matrix,
        atol=1e-4, rtol=1e-3,
    )


@pytest.mark.parametrize("direction", ["denoise", "noise"])
def test_last_block_last_position_carries_the_whole_effect(transformer_inspector, direction):
    result = transformer_inspector.patching.causal_trace(CLEAN, CORRUPTED, direction=direction)
    assert result.matrix[-1, -1].item() == pytest.approx(1.0, abs=1e-3)
    assert result.matrix[-1, :-1].abs().max() < 1e-3


def test_head_patching_matches_a_hand_written_patch(transformer_inspector):
    ins = transformer_inspector
    result = ins.patching.heads(CLEAN, CORRUPTED, target=7)
    assert result.matrix.shape == (2, 2) and result.columns == "head"

    name = f"{LAYER}.attn.c_proj"
    with ins._hooks.capture([name], capture_input=True) as cache:
        ins.logits(CLEAN)
    head = slice(8, 16)  # head 1 of 2 in a 16-wide model
    with ins.intervene({name: Replace(cache[f"{name}::input"][..., head], dims=head, where="input")}):
        patched = ins.logits(CORRUPTED)[0, -1, 7]
    clean, corrupted = ins.logits(CLEAN)[0, -1, 7], ins.logits(CORRUPTED)[0, -1, 7]
    assert result.matrix[0, 1].item() == pytest.approx(float((patched - corrupted) / (clean - corrupted)), abs=1e-3)


@pytest.mark.parametrize("by", ["position", "head"])
def test_attribution_patching_is_exact_for_a_tiny_change(by, transformer_inspector):
    """A first-order method must agree with exact patching as the change shrinks."""
    ins = transformer_inspector
    ins.model.double()
    embed = ins.model.get_input_embeddings().weight
    with torch.no_grad():
        embed[2] = embed[1] + 1e-5 * torch.randn(16)
        embed[7] = embed[1] + 1e-5 * torch.randn(16)
    exact = ins.patching.causal_trace if by == "position" else ins.patching.heads
    a = exact(CLEAN, CORRUPTED, target=7).matrix
    b = ins.patching.attribution_patching(CLEAN, CORRUPTED, target=7, by=by).matrix
    assert (a - b).abs().max() < 0.05 * a.abs().max()


def test_logit_diff_needs_a_foil(transformer_inspector):
    with pytest.raises(ValueError, match="foil"):
        transformer_inspector.patching.causal_trace(CLEAN, CORRUPTED, metric="logit_diff")
    result = transformer_inspector.patching.causal_trace(CLEAN, CORRUPTED, metric="logit_diff", target=1, foil=2)
    assert result.metric == "logit_diff" and result.foil == 2


def test_identical_runs_warn(transformer_inspector):
    with pytest.warns(UserWarning, match="no effect"):
        assert transformer_inspector.patching.causal_trace(CLEAN, CLEAN).matrix.eq(0).all()


def test_mean_ablation_covers_positions_beyond_the_dataset(transformer_inspector):
    result = transformer_inspector.patching.mean_ablation(CLEAN, [torch.tensor([[8, 8]])])
    assert result.matrix[0].abs().min() > 0


# ---------------------------------------------------------------- lens
def test_jacobian_matches_autograd(tiny_transformer):
    ins = Inspector(tiny_transformer.double(), device="cpu")
    lens = ins.lens.fit_jacobian([CLEAN], batch_size=5)
    block = tiny_transformer.transformer.h[1]
    h0 = ins.activations(CLEAN, [LAYER])[LAYER]

    def rest(h):
        out = block(h)
        return out[0] if isinstance(out, tuple) else out

    full = torch.autograd.functional.jacobian(rest, h0)[0, :, :, 0]  # (t', d_out, t, d_in)
    n = CLEAN.shape[1]
    expected = sum(full[b, :, a] for a in range(n) for b in range(a, n)) / (n * (n + 1) / 2)
    torch.testing.assert_close(lens.matrix(LAYER), expected.float(), atol=1e-5, rtol=1e-4)

    result = ins.lens.jacobian(CLEAN, lens)
    assert result.method == "jacobian" and result.kl[-1].abs().max() < 1e-3  # matrices are float32
    with pytest.raises(ValueError, match="not fitted"):
        lens.matrix("transformer.h.9")


def test_decision_layer(transformer_inspector):
    result = transformer_inspector.lens.logit(CLEAN)
    result.target_rank = torch.tensor([[0], [2], [0], [0]])
    result.layers = ["a", "b", "c", "d"]
    assert result.decision_layer(0) == "c"
    result.target_rank[-1] = 1
    assert result.decision_layer(0) is None
    transformer_inspector.lens.logit(CLEAN).plot()


# ---------------------------------------------------------------- steering
def test_steering_moves_the_target(transformer_inspector, token_dataset):
    ins = transformer_inspector
    for method in ("mean_diff", "pca", lambda p, n: p.mean(0) - n.mean(0)):
        vector = ins.steering.fit(token_dataset[:6], token_dataset[6:12], layer=LAYER, method=method)
        acts = [ins.collect(d, [LAYER])[LAYER] for d in (token_dataset[:6], token_dataset[6:12])]
        assert vector.score(acts[0]).mean() > vector.score(acts[1]).mean()
    sweep = ins.steering.sweep(CLEAN, vector, scales=[-5, 0, 5])
    assert sweep.values[1] == pytest.approx(float(ins.logits(CLEAN)[0, -1].log_softmax(-1).max()), abs=1e-5)
    assert len(set(sweep.values)) == 3
    sweep.plot()


def test_relative_scale_is_in_units_of_activation_norm(transformer_inspector, token_dataset):
    vector = transformer_inspector.steering.fit(token_dataset[:4], token_dataset[4:8], layer=LAYER)
    edit = vector.edit(0.5, relative=True)
    assert float((edit.scale * edit.vector).norm()) == pytest.approx(0.5 * vector.activation_norm, rel=1e-4)


# ---------------------------------------------------------------- attribution
def test_integrated_gradients_is_complete(transformer_inspector):
    ins = transformer_inspector
    result = ins.attribution.integrated_gradients(CLEAN, target=7, steps=200)
    with torch.no_grad():
        zero = ins.model(inputs_embeds=torch.zeros(1, 6, 16)).logits[0, -1, 7]
    assert result.scores.sum().item() == pytest.approx(float(ins.logits(CLEAN)[0, -1, 7] - zero), abs=1e-2)
    assert abs(result.convergence_delta) < 1e-2


def test_default_target_is_fixed_to_the_original_prediction(transformer_inspector):
    ins = transformer_inspector
    predicted = int(ins.logits(CLEAN)[0, -1].argmax())
    a, b = (ins.attribution.integrated_gradients(CLEAN, target=t, steps=20) for t in (None, predicted))
    assert a.target == predicted
    torch.testing.assert_close(a.scores, b.scores)


def test_target_fn_reading_one_row_is_averaged_correctly(transformer_inspector):
    a = transformer_inspector.attribution.integrated_gradients(CLEAN, target_fn=lambda x: x[0, -1, 7], steps=20)
    b = transformer_inspector.attribution.integrated_gradients(CLEAN, target=7, steps=20)
    torch.testing.assert_close(a.scores, b.scores, atol=1e-5, rtol=1e-3)


# ---------------------------------------------------------------- statistics
def test_cka_of_unrelated_noise_is_near_zero():
    from nndbg.analysis.geometry.base import _linear_cka

    torch.manual_seed(0)
    X, Y = torch.randn(60, 400), torch.randn(60, 400)
    assert _linear_cka(X, Y) > 0.8  # the bias being corrected
    assert abs(_linear_cka(X, Y, debiased=True)) < 0.1
    assert _linear_cka(X, X, debiased=True) == pytest.approx(1.0)


def _labelled(n=200, d=20, classes=2):
    torch.manual_seed(0)
    return [(torch.randn(1, d) + 2.0 * torch.eye(d)[i % classes], i % classes) for i in range(n)]


@pytest.mark.parametrize("classes", [2, 3])
def test_leace_removes_all_linear_information(classes):
    ins = Inspector(torch.nn.Sequential(torch.nn.Identity()), device="cpu")
    data = _labelled(classes=classes)
    result = ins.erasure.leace(data, concept="c", layer="0", holdout=0)
    X = torch.cat([x for x, _ in data])
    y = torch.tensor([label for _, label in data])
    erased = result.apply(X)
    means = torch.stack([erased[y == c].mean(0) for c in range(classes)])
    assert (means - means[0]).abs().max() < 1e-4  # equal class means <=> no linear signal
    assert torch.linalg.matrix_rank(torch.eye(20) - result.projection, atol=1e-4) == classes - 1


def test_erasure_reports_held_out_accuracy_and_plugs_into_the_model():
    ins = Inspector(torch.nn.Sequential(torch.nn.Identity()), device="cpu")
    result = ins.erasure.leace(_labelled(), concept="c", layer="0")
    before, after = result.test_accuracy_trace
    assert before > 0.85 and after < 0.7
    with ins.intervene({"0": result.edit()}):
        x = torch.randn(3, 20)
        torch.testing.assert_close(ins.logits(x), result.apply(x))
    inlp = ins.erasure.inlp(_labelled(), concept="c", layer="0")
    assert len(inlp.test_accuracy_trace) == len(inlp.accuracy_trace)
    result.plot()
    inlp.plot()
