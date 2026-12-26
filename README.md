# NNDbg — a diagnostic toolkit for neural networks

[![CI](https://github.com/Darsh-Nandu/neural-network-debugger/actions/workflows/ci.yml/badge.svg)](https://github.com/Darsh-Nandu/neural-network-debugger/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.md)

NNDbg wraps a PyTorch or HuggingFace model in a single `Inspector` and
answers the questions people actually ask when interpreting a neural
network: where a concept is encoded, which inputs caused an output, what
each attention head is doing, which layer causally produces a behaviour,
what features a layer's activations decompose into, and how similar the
representations of different layers (or different models) are.

## Analysis planes

| `inspector.<plane>` | Answers | Method |
|---|---|---|
| `lens` | What would each layer predict? | logit lens, Jacobian lens (experimental) |
| `patching` | What causally produces a behaviour? | causal tracing, head patching, attribution patching, mean ablation |
| `steering` | Can I push the model towards a behaviour? | contrastive steering vectors |
| `probing` | Where is concept X encoded? | cross-validated linear / SVM / MLP probes, with controls |
| `attribution` | Which inputs caused this output? | saliency, gradient×input, SmoothGrad, IG, Grad-CAM |
| `attention` | What does each head attend to? | per-head heatmaps, rollout, entropy |
| `erasure` | How do I remove a concept from representations? | LEACE, INLP |
| `geometry` | How similar are layers to each other (or to another model)? | debiased linear CKA, PCA, UMAP |
| `neurons` | What is each neuron doing? | dead neurons, top examples, kurtosis |
| `sae` | What features does a layer use? | train, attach and edit sparse autoencoders and transcoders |
| `latent` | Where do activations sit in a compressed space? | VAE latent space + anomaly detection |

Every result is a plain dataclass with `.plot()` (matplotlib), `.plotly()`
(interactive, optional), `.save("result.json")` and `nndbg.load_result(...)`.

Metrics, interventions, trainable models, architectures and whole planes are pluggable:
see [docs/EXTENDING.md](docs/EXTENDING.md). For how NNDbg compares with
circuit-tracer, TransformerLens, SAELens and others, see
[docs/COMPARISON.md](docs/COMPARISON.md).

## Installation

```bash
git clone https://github.com/Darsh-Nandu/neural-network-debugger
pip install -e "neural-network-debugger[plotly]"   # plotly is optional
```

## Quick start

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from nndbg import Inspector

model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
inspector = Inspector(model, tokenizer)

inspector.summary()          # model + all available planes

# Lens — at which layer does the answer appear?
inspector.lens.logit("The Eiffel Tower is in the city of", target=" Paris").plot()

# Attribution — which input tokens drove the prediction?
inspector.attribution.integrated_gradients("The capital of France is").plot()

# Attention — what does each head of layer 0 attend to?
inspector.attention.heads("The capital of France is", layer=0).plot()

# Probing — is sentiment decodable, and from which layer?
dataset = [
    ("I love this movie", 1), ("I hate this movie", 0),
    ("This is wonderful", 1), ("This is terrible", 0),
]
inspector.probing.fit(dataset, concept="sentiment", control=True).plot()
```

Inputs can be text, token ids or a tokenizer's output. Any plain `nn.Module`
works too; `tokenizer` is only needed for text.

![Logit lens on GPT-2](examples/results/logit_lens.png)

### Command line

```bash
nndbg lens gpt2 "The Eiffel Tower is in the city of" --target " Paris" -o lens.png
nndbg attribute gpt2 "The capital of France is"
nndbg trace gpt2 "The Brandenburg Gate is in the city of" "The Golden Gate Bridge is in the city of" --by head -o heads.json
```

### Activation patching / causal tracing

```python
clean = "The Brandenburg Gate is in the city of"
corrupted = "The Golden Gate Bridge is in the city of"   # same number of tokens

# Which (layer, position) recovers the clean prediction? Which heads?
inspector.patching.causal_trace(clean, corrupted).plot()
inspector.patching.heads(
    clean, corrupted, target=" Berlin", foil=" San", metric="logit_diff"
).plot()

# Gradient approximation: scans everything at once, confirm with the exact method
inspector.patching.attribution_patching(clean, corrupted).plot()

# Mean ablation: which positions carry above-average information?
inspector.patching.mean_ablation(clean, texts).plot()
```

### Steering

```python
vector = inspector.steering.fit(
    positive=["I love this movie, it is wonderful", "What a fantastic, joyful day"],
    negative=["I hate this movie, it is terrible", "What a horrible, miserable day"],
    layer="transformer.h.6", name="positivity", pooling="mean",
)
inspector.steering.generate("The food was", vector, scale=0.1, relative=True)
inspector.steering.sweep("The food was", vector, target=" good", foil=" bad", relative=True).plot()
```

`relative=True` measures strength in units of the layer's activation norm. Keep
it small: above about 0.2, GPT-2 starts to repeat itself.

### Train sparse autoencoders, then use them

```python
from nndbg import Zero

# Train on your own text: a list, a .txt file or a HuggingFace dataset
sae = inspector.sae.train(texts, layer=6, n_features=3072, steps=300, checkpoint="sae.pt")
inspector.sae.evaluate(sae, held_out)               # quality on unseen text
inspector.sae.explain(sae, texts).to_html("features.html")

# Attach it: its features become a layer of the network
inspector.attach(sae, "sae")
inspector.sae.attribute("sae", "The capital of France is").show()
with inspector.intervene({"sae": Zero(dims=[42])}):
    inspector.generate("Once upon a time")
```

Transcoders and models of your own design work the same way: see
[docs/TRAINING.md](docs/TRAINING.md). NNDbg contains no pre-trained models.

### Representational geometry

```python
dataset = texts   # a list of strings, or of token-id tensors

# How similar are the layers to each other?
layers = inspector.find_layers(r"h\.\d+$")
inspector.geometry.layer_similarity(dataset, layers=layers).plot()

# How much did fine-tuning change each layer?
base_inspector = Inspector(base_model, tokenizer)
inspector.geometry.compare(base_inspector, dataset, layers=layers).plot()

# 2-D PCA scatter of a layer's representations
inspector.geometry.pca(dataset, layer="transformer.h.6", labels=class_labels).plot()
```

### Neuron analysis and concept erasure

```python
# Dead neurons, top-activating examples, polysemanticity proxy
result = inspector.neurons.stats(dataset, layer="transformer.h.6.mlp.act", pooling="tokens")
print(result)                          # NeuronResult(... dead=12/3072 ...)
result.plot()                          # bar chart, dead neurons in red
result.polysemantic_neurons()          # low-kurtosis (broadly-activating) indices

# Remove a concept from a layer's representations; labelled is [(text, label), ...]
result = inspector.erasure.leace(labelled, concept="sentiment", layer="transformer.h.4")
print(result)                          # held-out probe accuracy before -> after
with inspector.intervene({result.layer: result.edit()}):
    inspector.logits("I love this movie")   # the model runs without the concept
```

## Worked example: sentiment in GPT-2 small

`examples/gpt2_sentiment.py` runs three planes on real data and saves the numbers in `examples/results/gpt2_sentiment.json`. Everything below comes from one run (600 SST-2 sentences, balanced, seed 0, CPU).

**Probing.** A logistic regression probe, 5-fold cross-validated, at every block:

![Probe accuracy per block](examples/results/probe_sentiment.png)

| Pooling | Block 0 | Best block | Accuracy at best | Block 11 |
| :--- | :---: | :---: | :---: | :---: |
| mean over tokens | 73.0% | 8 | 80.5% | 77.2% |
| last token | 63.2% | 11 | 75.3% | 75.3% |

Sentiment is easiest to read from the middle of the network when you average over the sentence, and it only reaches the last token in the final blocks.

**Erasure.** On block 8, scored on 120 sentences held out from the fit (chance is 50%):

| | Held-out probe accuracy |
| :--- | :---: |
| before | 80.8% |
| after LEACE (one direction) | 50.0% |
| after INLP (19 directions) | 64.2% |

LEACE removes everything a linear probe can use by editing a single direction. INLP removes many and still leaves some signal. Held-out scoring matters here: on its own training sentences the first probe reaches 100%, but it also reaches 100% on *shuffled* labels, where held-out accuracy is 50.8%.

**Patching.** Clean prompt "The Brandenburg Gate is in the city of" (GPT-2 predicts " Berlin"), corrupted prompt "The Golden Gate Bridge is in the city of". Restoring the clean activation at block 9 on the last token recovers the " Berlin" logit fully (recovery 1.07). Early blocks matter at the landmark's name instead:

![Causal trace](examples/results/causal_trace.png)

To reproduce:

```bash
pip install -e . datasets
python examples/gpt2_sentiment.py
```

The saved run took about 4 minutes on an 8-core laptop CPU. These numbers are for GPT-2 small on 600 sentences. They show the tool working on a real model and should not be read as a general claim about where sentiment lives.

## Development

```bash
git clone https://github.com/Darsh-Nandu/neural-network-debugger
cd neural-network-debugger
pip install -e ".[dev]"
ruff check nndbg tests
pytest
```
