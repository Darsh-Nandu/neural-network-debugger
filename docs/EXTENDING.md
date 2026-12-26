# Customizing NNDbg

Everything here is public API, imported from `nndbg`.

## Edit activations

`inspector.intervene` maps layer names to edits, active inside the `with` block:

```python
from nndbg import Add, Scale, Zero

with inspector.intervene({
    "transformer.h.5.mlp": Zero(),                          # knock out an MLP
    "transformer.h.6": [Add(vector, 2.0), Scale(0.9)],      # several, in order
    "transformer.h.7.mlp.c_fc": Zero(dims=[42, 99]),        # two neurons
    "transformer.h.8": lambda x: x.clamp(-10, 10),          # any function
}):
    logits = inspector.logits("The capital of France is")
```

Built in: `Zero`, `Scale`, `Add`, `Replace`, `Project`. All take `positions=`,
`dims=` and `where="output"|"input"`. For your own, subclass `Intervention` and
implement `edit(x)`, which receives only the selected slice:

```python
class AddNoise(nndbg.Intervention):
    def __init__(self, std, **kwargs):
        super().__init__(**kwargs)
        self.std = std

    def edit(self, x):
        return x + self.std * torch.randn_like(x)
```

## Measure something else

```python
@nndbg.register_metric("target_minus_mean")
def target_minus_mean(logits, ctx):          # logits: (batch, vocab)
    return logits[:, ctx.target] - logits.mean(-1)

inspector.patching.causal_trace(clean, corrupted, metric="target_minus_mean")
```

`ctx` holds `target`, `foil` and `reference` (the clean run's logits). You can
also pass the function itself as `metric=`.

## Add an analysis module

The API calls these modules *planes*:

```python
class NormAnalyzer:
    def __init__(self, inspector):
        self.inspector = inspector

    def per_layer(self, dataset):
        acts = self.inspector.collect(dataset, pooling="mean")
        return {name: x.norm(dim=-1).mean().item() for name, x in acts.items()}

nndbg.register_plane("norms", NormAnalyzer, "How large are activations?")
inspector.norms.per_layer(texts)
```

To ship it as a package that works once installed, declare an entry point:

```toml
[project.entry-points."nndbg.planes"]
norms = "my_package:NormAnalyzer"
```

Make its return type a dataclass that inherits from `nndbg.Result` and it gets
`save`, `to_dict` and `nndbg.load_result` for free.

## Train your own kind of model

Subclass `nndbg.ActivationModel`, train it with `inspector.fit`, and use it with
`inspector.attach`. See [TRAINING.md](TRAINING.md#5-train-a-model-of-your-own-design).

## Support another architecture

GPT-2, GPT-NeoX, OPT, Llama, Mistral, Qwen, Gemma, Phi-3, BERT, RoBERTa and
DistilBERT are detected. Check yours with `inspector.architecture`. For anything
else, say where things are:

```python
from nndbg import Architecture

def build(model):
    if type(model).__name__ != "MyTransformer":
        return None
    return Architecture(
        blocks=tuple(f"stack.{i}" for i in range(len(model.stack))),
        attn="attention", mlp="feedforward", head_out="proj",
        final_norm="norm", unembed="head", n_heads=8,
    )

nndbg.register_architecture("my-transformer", build)
```

Fill in what you have. An analysis that needs a missing part says which one.

## Other settings

- `Inspector(..., config=InspectorConfig(batch_size=64, max_length=256))`
- `pooling=` takes `"last"`, `"mean"`, `"first"`, `"max"`, `"tokens"` (one row
  per token) or a function `(acts, mask) -> (batch, hidden)`.
- `probing.fit(method=...)` takes a function returning any scikit-learn classifier.
- `steering.fit(method=...)` takes a function `(pos_acts, neg_acts) -> vector`.
