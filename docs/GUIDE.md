# Usage guide

Every analysis, with code you can paste. All of it starts from an `Inspector`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from nndbg import Inspector

model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
inspector = Inspector(model, tokenizer)
```

## Read predictions, inputs, attention and concepts

```python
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

![Logit lens on GPT-2](../examples/results/logit_lens.png)

## Activation patching / causal tracing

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

## Steering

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

## Train sparse autoencoders, then use them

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
[docs/TRAINING.md](TRAINING.md). NNDbg contains no pre-trained models.

## Representational geometry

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

## Neuron analysis and concept erasure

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

## Results

Every result is a dataclass: `.plot()` (matplotlib), `.plotly()` (interactive,
optional), `.save("result.json")`, and `nndbg.load_result("result.json")`.
