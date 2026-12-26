"""Training your own models on activations, and using them in the network."""
from __future__ import annotations

import warnings

import pytest
import torch
import torch.nn as nn

import nndbg
from nndbg import ActivationModel, Inspector, InspectorConfig, Scale, Zero
from nndbg.analysis.sae import SparseAutoencoder, Transcoder
from nndbg.training import ActivationStream, TrainConfig

BLOCK = "transformer.h.0"
MLP = "transformer.h.1.mlp"
IDS = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
pytestmark = pytest.mark.filterwarnings("ignore:Trained .* features on only")


class LinearMap(ActivationModel):
    def __init__(self, dim: int) -> None:
        super().__init__(dim=dim)
        self.linear = nn.Linear(dim, dim)

    def forward(self, x):
        return self.linear(x)

    def training_loss(self, x, y):
        loss = (self(x) - y).pow(2).mean()
        return loss, {"mse": loss}


@pytest.fixture
def ins(transformer_inspector) -> Inspector:
    return transformer_inspector


@pytest.fixture
def sae(ins, token_dataset) -> SparseAutoencoder:
    return ins.sae.train(token_dataset, layer=0, n_features=64, activation="topk:4", steps=60, batch_size=64)


@pytest.fixture
def transcoder(ins, token_dataset) -> Transcoder:
    return ins.sae.train_transcoder(token_dataset, layer=1, n_features=64, activation="topk:4", steps=60, batch_size=64)


# ---------------------------------------------------------------- data
def test_stream_yields_every_token_but_the_first_once_per_pass(ins):
    data = [torch.randint(1, 100, (n,)) for n in (5, 9, 3)]
    stream = ActivationStream(ins, data, read=BLOCK, batch_size=14)
    x, y = next(iter(stream))
    assert x is y and len(x) == 14 == stream.count()
    expected = torch.cat([ins.activations(d, [BLOCK])[BLOCK][0, 1:] for d in data])
    # same rows, shuffled
    assert torch.cdist(expected, x).min(dim=1).values.max() < 1e-4
    assert torch.cdist(x, expected).min(dim=1).values.max() < 1e-4


def test_large_data_is_streamed_without_losing_or_repeating_rows(ins):
    data = [torch.randint(1, 100, (9,)) for _ in range(60)]
    small = Inspector(ins.model, device="cpu", config=InspectorConfig(batch_size=1))
    stream = ActivationStream(small, iter(data), read=BLOCK, batch_size=8, buffer_size=100)
    rows = torch.cat([x for x, _ in stream])
    expected = torch.cat([ins.activations(d, [BLOCK])[BLOCK][0, 1:] for d in data])
    assert len(rows) == len(expected) == 480
    torch.testing.assert_close(rows.sum(0), expected.sum(0), atol=1e-3, rtol=1e-3)


def test_inputs_and_targets_stay_paired_through_shuffling(ins, token_dataset):
    mlp = ins.model.transformer.h[1].mlp
    stream = ActivationStream(ins, token_dataset, read=f"{MLP}::input", write=MLP, batch_size=50, buffer_size=100)
    batches = iter(stream)
    for _ in range(4):
        x, y = next(batches)
        with torch.no_grad():
            torch.testing.assert_close(mlp(x), y, atol=1e-5, rtol=1e-4)


def test_long_sequences_are_split_and_the_rest_of_the_network_is_skipped(ins):
    ran = []
    handle = ins.model.transformer.h[1].register_forward_hook(lambda *_: ran.append(1))
    stream = ActivationStream(ins, [torch.arange(1, 71)], read=BLOCK, context_size=32)
    assert [len(s) for s in stream.sequences()] == [32, 32, 6]
    assert sum(len(x) for x, _ in stream.activations()) == 67
    handle.remove()
    assert not ran


def test_text_files_and_dataset_rows(ins, tmp_path):
    from test_cli import WordTokenizer

    texts = Inspector(ins.model, WordTokenizer(), device="cpu")
    file = tmp_path / "data.txt"
    file.write_text("hello\n\nworld!\n")
    sizes = [
        [len(s) for s in ActivationStream(texts, source, read=BLOCK, **options).sequences()]
        for source, options in (
            (file, {}), (["hello", "world!"], {}), ([{"body": "hello"}, {"body": "world!"}], {"text_column": "body"}),
        )
    ]
    assert sizes == [[5, 6]] * 3
    with pytest.raises(ValueError, match="text_column"):
        list(ActivationStream(texts, [{"body": "x"}], read=BLOCK).sequences())
    with pytest.raises(FileNotFoundError):
        ActivationStream(texts, "missing.txt", read=BLOCK)


# ---------------------------------------------------------------- the trainer
def test_custom_model_learns_a_linear_layer_and_round_trips(ins, token_dataset, tmp_path):
    # ln_1's output is mapped linearly to this Conv1D's output, so it can be learned exactly.
    layer, target = "transformer.h.0.attn.c_proj::input", "transformer.h.0.attn.c_proj"
    model = ins.fit(LinearMap(16), token_dataset, layer=layer, target_layer=target, steps=600, lr=0.02, batch_size=64)
    assert model.history[-1]["mse"] < 1e-3 * model.history[0]["mse"]
    with ins.intervene(model.splice()):
        spliced = ins.logits(IDS)
    torch.testing.assert_close(spliced, ins.logits(IDS), atol=0.05, rtol=0)

    loaded = LinearMap.load(model.save(tmp_path / "map.pt"))
    x = torch.randn(3, 16)
    torch.testing.assert_close(loaded(x), model(x))
    assert (loaded.read, loaded.write, loaded.history) == (layer, target, model.history)
    with pytest.raises(ValueError, match="not a SparseAutoencoder"):
        SparseAutoencoder.load(tmp_path / "map.pt")


def test_training_is_repeatable_and_leaves_random_state_and_network_alone(ins, token_dataset):
    before = {k: v.clone() for k, v in ins.model.state_dict().items()}
    torch.manual_seed(5)
    expected = torch.rand(1)
    torch.manual_seed(5)
    a = ins.sae.train(token_dataset, layer=0, n_features=32, steps=5)
    assert torch.rand(1) == expected
    b = ins.sae.train(token_dataset, layer=0, n_features=32, steps=5)
    assert torch.equal(a.encoder.weight, b.encoder.weight)
    assert all(torch.equal(v, before[k]) for k, v in ins.model.state_dict().items())
    assert all(p.grad is None for p in ins.model.parameters())


def test_options_callback_checkpoint_and_resume(ins, token_dataset, tmp_path):
    file, seen = tmp_path / "new" / "sae.pt", []
    options = dict(layer=0, n_features=32, batch_size=64)
    ins.sae.train(
        token_dataset, steps=50, log_every=10, checkpoint=file,
        callback=lambda step, model, metrics: seen.append(step) or step < 30, **options,
    )
    assert seen == [1, 10, 20, 30] and file.exists() and not file.with_name("sae.pt.partial").exists()
    resumed = ins.sae.train(token_dataset, steps=20, resume=file, **options)
    assert resumed.history[-1]["step"] == 50
    with pytest.raises(ValueError, match="not both"):
        TrainConfig(steps=1, epochs=1)
    with pytest.raises(TypeError):
        ins.sae.train(token_dataset, layer=0, no_such_option=1)


def test_generator_that_runs_out_warns(ins, token_dataset):
    with pytest.warns(UserWarning, match="ran out"):
        ins.sae.train(iter(token_dataset * 4), layer=0, n_features=32, steps=500, batch_size=64, buffer_size=128)
    with pytest.raises(ValueError, match="steps="):
        ins.sae.train(iter(token_dataset), layer=0, n_features=32, epochs=2)


# ---------------------------------------------------------------- sparse models
@pytest.mark.parametrize("activation", ["topk:4", "batchtopk:4", "relu"])
def test_sae_recovers_the_features_that_generated_the_data(activation):
    """Data built from known sparse directions: the ground truth is available."""
    torch.manual_seed(0)
    truth = nn.functional.normalize(torch.randn(24, 32), dim=-1)
    codes = (torch.rand(6000, 24) < 4 / 24) * (1 + torch.rand(6000, 24))
    data = list((codes @ truth).split(1))
    toy = Inspector(nn.Sequential(nn.Identity()), device="cpu", config=InspectorConfig(batch_size=2000))
    sae = toy.sae.train(data, layer="0", n_features=48, activation=activation, steps=1500, lr=3e-3, batch_size=512)
    found = (truth @ sae.decoder.weight).max(dim=1).values
    assert (found > 0.9).float().mean() > 0.9
    assert sae.history[-1]["explained_variance"] > 0.85
    sae.eval()
    assert sae.encode(codes[:500] @ truth).gt(0).sum(-1).float().mean() < 12


def test_quality_report_and_repr(ins, sae, token_dataset):
    result = ins.sae.evaluate(sae, token_dataset)
    assert result.n_tokens == 24 * 7 and result.l0 <= 4
    assert 0 < result.explained_variance <= 1
    assert "explained variance" in repr(sae) and "l0" in repr(result)
    result.plot()


def test_perfect_model_recovers_all_the_loss(ins, sae, token_dataset):
    class Perfect(SparseAutoencoder):
        def features_of(self, x):
            return x

        def encode(self, x):
            return x

        def decode(self, features):
            return features

        def forward(self, x):
            return x, x

    perfect = Perfect(16, 16, activation="topk:2")
    perfect.read = perfect.write = BLOCK
    perfect.skip_first = 1
    result = ins.sae.evaluate(perfect, token_dataset)
    assert result.explained_variance == pytest.approx(1.0) and result.loss_recovered == pytest.approx(1.0, abs=1e-3)


def test_little_data_is_flagged(ins, token_dataset):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ins.sae.train(token_dataset, layer=0, n_features=32, steps=2)
    assert any("only 168 different tokens" in str(w.message) for w in caught)


def test_feature_report(ins, sae, token_dataset, tmp_path):
    report = ins.sae.explain(sae, token_dataset, features=[1, 5], examples=3)
    feature = 5
    acts = torch.stack([sae.features_of(ins.activations(t, [BLOCK])[BLOCK])[0, :, feature] for t in token_dataset])
    assert report.max_activation[1] == pytest.approx(max(0.0, float(acts.max())), abs=1e-4)
    assert all(len(p) <= 3 for p in report.passages)
    report.show()
    page = report.to_html(tmp_path / "r.html").read_text()
    assert "Feature 5" in page and "<script" not in page
    assert nndbg.load_result(report.save(tmp_path / "r.json")).features == report.features


# ---------------------------------------------------------------- attaching
@pytest.mark.parametrize("which", ["sae", "transcoder"])
def test_attached_features_are_a_layer(which, request, ins, token_dataset):
    model = request.getfixturevalue(which)
    base = ins.logits(IDS)
    with ins.attach(model, "dict"):
        assert ins.attached == ["dict"]
        features = ins.activations(IDS, ["dict"])["dict"]
        assert features.shape == (1, 8, 64) and features[:, 0].abs().max() == 0
        assert torch.equal(ins.logits(IDS), base)  # observing changes nothing
        with ins.intervene({"dict": lambda f: f * 1.0}):
            torch.testing.assert_close(ins.logits(IDS), base)

        # editing through the layer and through edits() is the same thing
        feature = int(features[0, 1:].sum(0).argmax())
        with ins.intervene({"dict": Zero(dims=[feature])}):
            off = ins.logits(IDS)
        with ins.intervene(model.edits(set={feature: 0})):
            torch.testing.assert_close(ins.logits(IDS), off)
        assert (off - base).abs().max() > 1e-6

        # ... and equals subtracting the feature's direction by hand
        contribution = features[..., feature, None] * model.direction(feature)
        with ins.intervene({model.write: lambda y: y - contribution}):
            torch.testing.assert_close(ins.logits(IDS), off, atol=1e-5, rtol=1e-4)
    assert not ins.attached
    with pytest.raises(KeyError):
        ins.activations(IDS, ["dict"])


def test_every_analysis_accepts_an_attached_model(ins, sae, token_dataset):
    ins.attach(sae)
    labelled = [(t, i % 2) for i, t in enumerate(token_dataset)]
    other = IDS.clone()
    other[0, 3] = 50
    assert ins.probing.fit(labelled, concept="c", layers=["sae", BLOCK]).layers == ["sae", BLOCK]
    assert ins.neurons.stats(token_dataset, layer="sae", pooling="tokens").n_neurons == 64
    assert ins.geometry.layer_similarity(token_dataset, layers=["sae", BLOCK]).similarity[0, 0] == pytest.approx(1)
    assert ins.patching.causal_trace(IDS, other, layers=["sae"]).matrix.shape == (1, 8)
    assert ins.patching.attribution_patching(IDS, other, layers=["sae"]).matrix.abs().sum() > 0
    ins.detach()
    assert not ins.attached


def test_replace_mode_runs_the_network_on_the_model_until_detached(ins, sae):
    base = ins.logits(IDS)
    with ins.intervene(sae.splice()):
        spliced = ins.logits(IDS)
    attached = ins.attach(sae, mode="replace")
    torch.testing.assert_close(ins.logits(IDS), spliced)
    assert (spliced - base).abs().max() > 1e-6
    torch.testing.assert_close(spliced[:, 0], base[:, 0])  # the first token is left alone
    attached.detach()
    assert torch.equal(ins.logits(IDS), base)


def test_attach_from_file_and_models_without_features(ins, sae, tmp_path):
    ins.attach(str(sae.save(tmp_path / "s.pt")), "from_file")
    torch.testing.assert_close(ins.activations(IDS, ["from_file"])["from_file"], sae.features_of(ins.activations(IDS, [BLOCK])[BLOCK]))
    with pytest.raises(ValueError, match="already attached"):
        ins.attach(sae, "from_file")
    with pytest.raises(ValueError, match="layer of the network"):
        ins.attach(sae, BLOCK)
    linear = LinearMap(16)
    with pytest.raises(RuntimeError, match="layer"):
        ins.attach(linear)
    with pytest.raises(TypeError, match="replace"):
        ins.attach(linear, layer=BLOCK)
    base = ins.logits(IDS)
    with torch.no_grad():
        linear.linear.weight.copy_(torch.eye(16))
        linear.linear.bias.zero_()
    with ins.attach(linear, layer=BLOCK, mode="replace"):
        torch.testing.assert_close(ins.logits(IDS), base)


def test_vae_can_be_saved_and_attached(ins, token_dataset, tmp_path):
    vae = ins.latent.train(token_dataset, layer=BLOCK, latent_dim=3, epochs=3)
    with ins.attach(vae.save(tmp_path / "vae.pt")):
        assert ins.activations(IDS, ["vae"])["vae"].shape == (1, 8, 3)


# ---------------------------------------------------------------- using features
@pytest.mark.parametrize("which", ["sae", "transcoder"])
def test_feature_attribution_matches_small_edits(which, request, ins):
    """The gradient estimate must agree with slightly scaling the feature."""
    model = request.getfixturevalue(which).double()
    ins.model.double()
    result = ins.sae.attribute(model, IDS, target=7)
    assert result.value == pytest.approx(float(ins.logits(IDS)[0, -1, 7]))
    eps = 1e-4
    for feature, score in result.top(3):
        with ins.intervene(model.edits(scale={feature: 1 - eps})):
            change = result.value - float(ins.logits(IDS)[0, -1, 7])
        assert change / eps == pytest.approx(score, rel=0.01, abs=1e-6)
    result.show()
    result.plot()


def test_generation_uses_features_at_every_step(tiny_transformer, token_dataset):
    from test_cli import WordTokenizer

    ins = Inspector(tiny_transformer, WordTokenizer(), device="cpu")
    sae = ins.sae.train(token_dataset, layer=0, n_features=64, activation="topk:4", steps=20)
    plain = ins.generate("abc", max_new_tokens=6)
    with ins.intervene(sae.edits(scale={3: 1.0})):
        assert ins.generate("abc", max_new_tokens=6) == plain
    # with and without the KV cache, an edit must have the same effect
    with ins.attach(sae), ins.intervene({"sae": Scale(20.0)}):
        cached = ins.generate("abc", max_new_tokens=6)
        assert ins.generate("abc", max_new_tokens=6, use_cache=False) == cached
    vector = sae.steering_vector(3)
    assert vector.layer == BLOCK and vector.activation_norm > 0
    assert ins.steering.generate("abc", vector, scale=0.0, max_new_tokens=6) == plain


def test_edits_reject_unknown_features(sae):
    with pytest.raises(IndexError):
        sae.edits(set={64: 0})


def test_train_sae_command(tiny_transformer, monkeypatch, tmp_path, capsys):
    from test_cli import WordTokenizer

    from nndbg import cli

    monkeypatch.setattr(cli, "_load", lambda args: Inspector(tiny_transformer, WordTokenizer(), device="cpu"))
    data, out, page = tmp_path / "d.txt", tmp_path / "s.pt", tmp_path / "r.html"
    data.write_text("\n".join(f"some text number {i}" for i in range(30)))
    command = ["train-sae", "m", str(data), "--layer", "0", "-o", str(out), "--features", "32", "--steps", "5"]
    assert cli.main([*command, "--held-out", "5", "--report", str(page)]) == 0
    assert "loss_recovered" in capsys.readouterr().out and page.exists()
    assert SparseAutoencoder.load(out).n_features == 32
    assert cli.main([*command, "--held-out", "50"]) == 1
    assert "held-out" in capsys.readouterr().err
