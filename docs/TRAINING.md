# Training models and using them in the network

NNDbg contains no pre-trained models. It makes your own easy to train, and then
makes them part of the network you are studying.

```
your text ──> train ──> save ──> attach ──> read, edit, steer, patch, explain
```

## 1. Train

A sparse autoencoder (SAE) rewrites a layer's activations as a few active
features out of thousands. One call:

```python
sae = inspector.sae.train(texts, layer=6, n_features=3072, steps=300, checkpoint="sae.pt")
print(sae)      # explained variance, active features per token, dead features
```

`texts` can be a list, a generator, a HuggingFace dataset, or the path of a
`.txt` file with one text per line. It is streamed, so it can be larger than
memory. Or from a terminal:

```bash
nndbg train-sae gpt2 corpus.txt --layer 6 -o sae.pt --report features.html
```

A **transcoder** learns what an MLP *computes*, rather than what a layer holds:

```python
transcoder = inspector.sae.train_transcoder(texts, layer=6, n_features=3072, steps=300)
```

What you may want to change:

| Option | Default | Meaning |
|---|---|---|
| `n_features` | 8 × layer width | how many features to learn |
| `activation` | `"topk:32"` | also `"batchtopk:32"`, or `"relu"` with `l1_coeff` |
| `steps` / `epochs` | 2000 steps | how long to train |
| `batch_size`, `lr` | 1024 tokens, 0.001 | the optimizer |
| `checkpoint`, `resume` | – | save while training; continue from a file or model |
| `callback` | – | `fn(step, model, metrics)`; return `False` to stop |

All options are listed in `nndbg.TrainConfig`.

**How much text?** Aim for 100 or more tokens per feature. NNDbg warns below 10.
**How long?** Most of the time goes into running the network over your text. On an
8-core laptop CPU, GPT-2 reads about 1,600 tokens per second. Training on a GPU has not been
tested yet.

## 2. Check it

Always on text it was not trained on:

```python
print(inspector.sae.evaluate(sae, held_out))
```

- `explained_variance`: how much of the activation it rebuilds.
- `l0`: active features per token. Lower is easier to interpret.
- `loss_recovered`: run the network on the reconstruction. 100% = it predicts as
  well as before, 0% = as badly as with the layer deleted.
- `never_fired`: features that did nothing on this text.

## 3. See what features mean

```python
report = inspector.sae.explain(sae, texts)
report.show()                    # tokens that activate each feature, in context
report.to_html("features.html")  # the same as a page to browse or share
```

## 4. Attach it and use it

Attaching turns the features into a **layer of the network**. Its name works
wherever a layer name does:

```python
from nndbg import Scale, Zero

inspector.attach("sae.pt", "sae")

features = inspector.activations("The film was great", ["sae"])["sae"]

# Which features caused this prediction?
inspector.sae.attribute("sae", "The capital of France is", target=" Paris").show()

# Change features while the network runs, also during generation
with inspector.intervene({"sae": Zero(dims=[42])}):
    inspector.generate("Once upon a time")
with inspector.intervene({"sae": Scale(3.0, dims=[7, 42])}):
    inspector.logits("Once upon a time")

# Every other analysis
inspector.probing.fit(labelled, concept="sentiment", layers=["sae", "transformer.h.6"])
inspector.patching.causal_trace(clean, corrupted, layers=["sae"])
inspector.neurons.stats(texts, layer="sae", pooling="tokens")

inspector.detach("sae")
```

Attaching changes nothing by itself, and an edit changes only the features you
name. What the SAE fails to reconstruct is left as it was.

To run the network *on* the reconstruction, attach with `mode="replace"`. In a
`with` statement, a model detaches itself at the end:

```python
with inspector.attach(sae, mode="replace"):
    inspector.generate("Once upon a time")
```

Steer with a single feature like with any steering vector:

```python
inspector.steering.generate("I watched the film and", sae.steering_vector(42), scale=0.3, relative=True)
```

## 5. Train a model of your own design

Subclass `ActivationModel` and write its loss. Data collection, shuffling,
schedules, progress, checkpoints, saving and attaching come with it:

```python
import torch.nn as nn
from nndbg import ActivationModel

class LowRank(ActivationModel):
    def __init__(self, dim, rank):
        super().__init__(dim=dim, rank=rank)      # saved with the weights
        self.down = nn.Linear(dim, rank)
        self.up = nn.Linear(rank, dim)

    def encode(self, x):                          # encode + decode: its features
        return self.down(x)                       # can be attached as a layer

    def decode(self, features):
        return self.up(features)

    def training_loss(self, x, y):
        loss = (self.decode(self.encode(x)) - y).pow(2).mean()
        return loss, {"mse": loss}                # shown in progress and history

model = inspector.fit(LowRank(768, 16), texts, layer="transformer.h.6", steps=200)
model.save("lowrank.pt")

with inspector.attach("lowrank.pt", "lowrank"):
    inspector.activations("Hello there, world", ["lowrank"])["lowrank"]
```

- `target_layer=` trains `x -> y` between two layers.
- A model with only `forward(x)` can be attached with `mode="replace"`.
- Override `setup(x, y)` to look at the data first, and `after_step()` to
  enforce a constraint.

Model files are loaded without executing any code in them.
