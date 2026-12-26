# Usage guide

Working code for every analysis module.

| Section | Topics |
|:---|:---|
| **[Setup](#setup)** | Load a model, prepare inputs |
| **[Inspect](#inspect)** | [Lens](#lens) · [Probing](#probing) · [Attention](#attention) · [Neurons](#neurons) · [Geometry](#geometry) · [Latent space](#latent-space) |
| **[Explain](#explain)** | [Patching](#patching) · [Attribution](#attribution) |
| **[Intervene](#intervene)** | [Editing activations](#editing-activations) · [Steering](#steering) · [Concept erasure](#concept-erasure) |
| **[Train](#train)** | [Sparse autoencoders](#sparse-autoencoders) · [Your own models](#your-own-models) |
| **[Command line](#command-line)** | Run analyses without writing Python |
| **[Results and settings](#results-and-settings)** | Save, load, batch size, layer names |

## Setup

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from nndbg import Inspector

model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
inspector = Inspector(model, tokenizer)

inspector.summary()      # the model and the available analyses
```

Inputs can be text, token ids or a tokenizer's output. Any `torch.nn.Module`
works, and `tokenizer` is only needed for text.

The examples below share this small dataset so that they run as they are. For
real conclusions, use hundreds of examples.

```python
labelled = [
    ("I love this movie", 1), ("I hate this movie", 0),
    ("This is wonderful", 1), ("This is terrible", 0),
    ("What a joyful day", 1), ("What a miserable day", 0),
    ("The food was delicious", 1), ("The food was awful", 0),
    ("A brilliant, moving story", 1), ("A dull, lifeless story", 0),
    ("She was kind and funny", 1), ("She was cruel and boring", 0),
]
texts = [text for text, label in labelled]
class_labels = [label for text, label in labelled]
held_out = ["A warm and honest film", "The service was slow and rude"]
layer = "transformer.h.6"
```

## Inspect

### Lens

Read what the model would predict if it stopped after each layer.

```python
result = inspector.lens.logit("The Eiffel Tower is in the city of", target=" Paris")
result.plot()
result.predictions()         # top prediction and its probability, layer by layer
result.decision_layer()      # the first layer from which the final answer holds
```

![Logit lens on GPT-2](../examples/results/logit_lens.png)

The Jacobian lens is experimental. It is fitted on your own text first, and needs
far more of it than this example (see the [comparison](COMPARISON.md)).

```python
fitted = inspector.lens.fit_jacobian(texts[:4], layers=[layer])
inspector.lens.jacobian("The Eiffel Tower is in the city of", fitted).plot()
```

### Probing

Test in which layers a concept can be read from the activations.

```python
result = inspector.probing.fit(labelled, concept="sentiment", control=True)
result.plot()
result.best_layer()
```

`control=True` repeats the test with shuffled labels, to show what chance looks
like. `method=` takes `"logistic"`, `"svm"`, `"mlp"` or a function that returns
any scikit-learn classifier.

### Attention

```python
inspector.attention.heads("The capital of France is", layer=0).plot()   # each head's pattern
inspector.attention.rollout("The capital of France is").plot()          # combined over layers
inspector.attention.entropy("The capital of France is").plot()          # focused or spread out?
```

### Neurons

```python
result = inspector.neurons.stats(texts, layer="transformer.h.6.mlp.act", pooling="tokens")
result.plot()                        # activity per neuron, dead ones in red
result.polysemantic_neurons()        # neurons that respond broadly

# The inputs that activate one neuron most
inspector.neurons.top_activating(texts, layer="transformer.h.6.mlp.act", neuron=42)
```

### Geometry

Compare the representations of layers, or of two models.

```python
layers = inspector.find_layers(r"h\.\d+$")
inspector.geometry.layer_similarity(texts, layers=layers).plot()

# How much did fine-tuning change each layer?
base_model = AutoModelForCausalLM.from_pretrained("gpt2")   # your model before fine-tuning
base_inspector = Inspector(base_model, tokenizer)
inspector.geometry.compare(base_inspector, texts, layers=layers).plot()

# Two-dimensional map of one layer
inspector.geometry.pca(texts, layer=layer, labels=class_labels).plot()
```

`inspector.geometry.umap(...)` takes the same arguments as `pca` and needs
`pip install umap-learn`.

### Latent space

Train a small variational autoencoder on a layer, then find inputs whose
activations look unusual.

```python
vae = inspector.latent.train(texts, layer=layer, latent_dim=2, epochs=20)
result = inspector.latent.encode(texts, layer=layer, vae=vae, labels=class_labels)
result.plot()
result.anomalies()           # positions of unusual inputs in the list
```

## Explain

### Patching

Find which layers, tokens and heads cause an answer. NNDbg runs a corrupted
prompt, restores one original activation at a time, and measures how much of the
original answer returns. Both prompts need the same number of tokens.

```python
clean = "The Brandenburg Gate is in the city of"
corrupted = "The Golden Gate Bridge is in the city of"

result = inspector.patching.causal_trace(clean, corrupted)
result.plot()
result.top_cells(3)          # the strongest layers and positions

# Attention heads, scored by " Berlin" against " San"
inspector.patching.heads(
    clean, corrupted, target=" Berlin", foil=" San", metric="logit_diff"
).plot()
```

![Causal trace of GPT-2](assets/tracing.svg)

```python
# Fast estimate from gradients: scan everything, then confirm with causal_trace
inspector.patching.attribution_patching(clean, corrupted).plot()

# Which positions carry more than average information?
inspector.patching.mean_ablation(clean, texts).plot()
```

Metrics: `"logit"`, `"prob"`, `"logprob"`, `"logit_diff"`, `"neg_kl"`, or
[your own](EXTENDING.md#measure-something-else).

### Attribution

Score how much each input token contributed to the prediction.

```python
prompt = "The capital of France is"
inspector.attribution.integrated_gradients(prompt).plot()
inspector.attribution.gradient_x_input(prompt).top_k(3)
inspector.attribution.smoothgrad(prompt, n_samples=10, seed=0)
inspector.attribution.saliency(prompt)
inspector.attribution.gradcam(prompt, layer=layer)
```

All of them explain the model's own prediction unless you pass `target=`.

## Intervene

### Editing activations

Edits are active inside the `with` block, during a forward pass or while
generating text.

```python
from nndbg import Scale, Zero

with inspector.intervene({
    "transformer.h.5.mlp": Zero(),
    "transformer.h.8.attn": Scale(0.5),
}):
    inspector.generate("The capital of France is", max_new_tokens=20)
```

`Zero`, `Scale`, `Add`, `Replace` and `Project` can target single positions and
neurons. See [Customizing NNDbg](EXTENDING.md#edit-activations).

### Steering

Learn a direction from example sentences, then push the model along it.

```python
vector = inspector.steering.fit(
    positive=["I love this movie, it is wonderful", "What a fantastic, joyful day"],
    negative=["I hate this movie, it is terrible", "What a horrible, miserable day"],
    layer=layer, name="positivity", pooling="mean",
)
inspector.steering.generate("The food was", vector, scale=-0.1, relative=True)
inspector.steering.sweep("The food was", vector, target=" good", foil=" bad", relative=True).plot()
```

| Model | Completion of “The food was” |
|:---|:---|
| **GPT-2** | delicious, and the service was great. I ordered the chicken and the fries. |
| **GPT-2, steered to negative** | so bad, I had to go to my house. |

`relative=True` measures strength in units of the layer's activation norm. Keep
it small: above about 0.2, GPT-2 starts to repeat itself.

### Concept erasure

Remove a concept from a layer, and check that a probe can no longer find it.

```python
result = inspector.erasure.leace(labelled, concept="sentiment", layer=layer)
print(result)                               # held-out probe accuracy, before and after

with inspector.intervene({result.layer: result.edit()}):
    inspector.logits("I love this movie")   # the model runs without the concept

inspector.erasure.inlp(labelled, concept="sentiment", layer=layer)   # iterative alternative
```

LEACE is the better default. In the [worked example](../examples/README.md), it
removed sentiment fully with one direction, while INLP needed 19 and left some.

## Train

### Sparse autoencoders

Split a layer into readable features, then use them as a layer of the network.

```python
sae = inspector.sae.train(texts, layer=6, n_features=3072, steps=300)
inspector.sae.evaluate(sae, held_out)                        # quality on unseen text
inspector.sae.explain(sae, texts).to_html("features.html")   # what each feature means
inspector.sae.decompose(texts, sae=sae).top_features(5)      # most active features

sae.save("sae.pt")
sae = inspector.sae.load("sae.pt")

inspector.attach(sae, "sae")
inspector.sae.attribute("sae", "The capital of France is").show()
with inspector.intervene({"sae": Zero(dims=[42])}):
    inspector.generate("The capital of France is")
inspector.detach("sae")
```

![Features of a sparse autoencoder trained on GPT-2 layer 6](assets/features.svg)

`inspector.sae.train_transcoder` trains a transcoder in the same way. NNDbg
includes no pre-trained models. The [training guide](TRAINING.md) covers data,
options and quality checks.

### Your own models

`inspector.fit` trains any `ActivationModel` you write, and `inspector.attach`
puts it to use. See
[Train a model of your own design](TRAINING.md#5-train-a-model-of-your-own-design).

## Command line

```bash
nndbg lens gpt2 "The Eiffel Tower is in the city of" --target " Paris" -o lens.png
nndbg attribute gpt2 "The capital of France is"
nndbg train-sae gpt2 corpus.txt --layer 6 -o sae.pt --report features.html
```

| Command | Purpose |
|:---|:---|
| `nndbg summary` | Show a model's size and structure |
| `nndbg layers` | List the layer names |
| `nndbg planes` | List the available analyses, including plugins |
| `nndbg lens` | Read the prediction at every layer |
| `nndbg attribute` | Score each input token |
| `nndbg trace` | Run a causal trace over tokens, or over heads with `--by head` |
| `nndbg train-sae` | Train a sparse autoencoder or transcoder from a text file or dataset |

For the analysis commands, `-o` saves a chart (`.png`, `.svg`, `.pdf`) or the numbers
(`.json`). `train-sae` saves the model (`.pt`). Run any
command with `--help` for its options.

## Results and settings

Every analysis returns a result with the same tools:

```python
import nndbg

result = inspector.lens.logit("The capital of France is")
result.plot()                                    # matplotlib
result.save("lens.json")
result = nndbg.load_result("lens.json")
```

Most results also have `.plotly()` for interactive charts, which needs the
`plotly` extra.

To find layer names and read activations directly:

```python
inspector.layers()                                # every layer name
inspector.components("mlp")                       # one name per block: "block", "attn" or "mlp"
inspector.activations("Hello world", [layer])[layer].shape
inspector.collect(texts, [layer], pooling="mean")[layer].shape
```

`pooling=` sets how token activations become one row per example: `"last"`,
`"mean"`, `"first"`, `"max"`, or `"tokens"` for one row per token.

For larger datasets, raise the batch size:

```python
from nndbg import InspectorConfig

inspector = Inspector(model, tokenizer, config=InspectorConfig(batch_size=64, max_length=256))
```
