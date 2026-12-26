<p align="center">
  <img alt="NNDbg: interpretability and debugging for PyTorch and Hugging Face models" src="docs/assets/banner.svg" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Darsh-Nandu/neural-network-debugger/actions/workflows/ci.yml"><img alt="CI status" src="https://img.shields.io/github/actions/workflow/status/Darsh-Nandu/neural-network-debugger/ci.yml?branch=main&style=for-the-badge&label=CI"></a>
  <a href="https://www.python.org"><img alt="Python 3.10 or later" src="https://img.shields.io/badge/python-3.10+-3451b8?style=for-the-badge"></a>
  <a href="CHANGELOG.md"><img alt="Version 0.3.0" src="https://img.shields.io/badge/version-0.3.0-3451b8?style=for-the-badge"></a>
  <a href="LICENSE.md"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-3451b8?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="docs/GUIDE.md"><b>Documentation</b></a> &nbsp;•&nbsp;
  <a href="#quickstart"><b>Quickstart</b></a> &nbsp;•&nbsp;
  <a href="docs/TRAINING.md"><b>Training guide</b></a> &nbsp;•&nbsp;
  <a href="examples/README.md"><b>Examples</b></a> &nbsp;•&nbsp;
  <a href="CHANGELOG.md"><b>Changelog</b></a>
</p>

## What you can do

<table>
  <tr>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-inspect.svg" width="32"><br>
      <b><a href="docs/GUIDE.md#read-predictions-inputs-attention-and-concepts">Inspect</a></b><br>
      Decode predictions, attention, neurons and concepts at every layer.
    </td>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-explain.svg" width="32"><br>
      <b><a href="docs/GUIDE.md#activation-patching--causal-tracing">Explain</a></b><br>
      Trace an answer to the inputs, attention heads and layers that cause it.
    </td>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-intervene.svg" width="32"><br>
      <b><a href="docs/EXTENDING.md#edit-activations">Intervene</a></b><br>
      Ablate, steer or replace any activation, even during generation.
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-train.svg" width="32"><br>
      <b><a href="docs/TRAINING.md">Train</a></b><br>
      Build sparse autoencoders on your own data and attach them as layers.
    </td>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-extend.svg" width="32"><br>
      <b><a href="docs/EXTENDING.md">Extend</a></b><br>
      Add your own metrics, architectures, models and analysis plugins.
    </td>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-automate.svg" width="32"><br>
      <b><a href="#command-line">Automate</a></b><br>
      Run analyses from the terminal and save the results as JSON.
    </td>
  </tr>
</table>

## Installation

```bash
pip install git+https://github.com/Darsh-Nandu/neural-network-debugger
```

For interactive Plotly charts, install the optional extra:

```bash
pip install "nndbg[plotly] @ git+https://github.com/Darsh-Nandu/neural-network-debugger"
```

**Requirements:** Python 3.10+, PyTorch 2.1+ and Transformers 4.40+.

## Quickstart

Wrap a model in an `Inspector`, then run any analysis on it. This example reads
GPT-2's prediction at every layer as it completes a sentence:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from nndbg import Inspector

model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
inspector = Inspector(model, tokenizer)

result = inspector.lens.logit("The Eiffel Tower is in the city of", target=" Paris")
result.plot()
result.save("lens.json")
```

<img alt="GPT-2's top prediction at layers 5 to 11 for each token. At the last token it moves from 'the' through East, Ing, Rome and London to Paris in layers 10 and 11." src="docs/assets/lens.svg" width="100%">

Each cell is the model's top prediction after that layer, and brighter cells are
more confident. In the last column, GPT-2 considers Rome and London before it
settles on **Paris** in layer 10.

## How it works

NNDbg attaches to a model you already have. It doesn't change your code or
weights, and it removes every edit when you are done.

<img alt="Architecture: your model connects to the Inspector, which feeds four groups of analyses (inspect, explain, intervene, train) that produce charts, JSON files, HTML reports and Python objects. Edits and trained models run back inside the network." src="docs/assets/architecture.svg" width="100%">

## Core workflows

### Causal tracing

Find which layers and tokens produce an answer. NNDbg runs the model on a
corrupted prompt, restores one original activation at a time, and measures how
much of the original answer returns.

```python
trace = inspector.patching.causal_trace(
    clean="The Brandenburg Gate is in the city of",
    corrupted="The Golden Gate Bridge is in the city of",
)
trace.plot()
```

<img alt="Causal trace of GPT-2. In layers 0 to 5 the answer depends on the landmark's name. In layers 8 to 11 it has moved to the last token." src="docs/assets/tracing.svg" width="100%">

### Model editing and steering

Switch off, scale or replace any layer, position or neuron. Edits work in a
single forward pass and throughout text generation.

```python
from nndbg import Scale, Zero

with inspector.intervene({
    "transformer.h.5.mlp": Zero(),
    "transformer.h.8.attn": Scale(0.5),
}):
    inspector.generate("The capital of France is")
```

Steering goes further: it learns a direction from example sentences and pushes
the model along it.

```python
sentiment = inspector.steering.fit(
    positive=["I love this movie, it is wonderful", "What a fantastic, joyful day"],
    negative=["I hate this movie, it is terrible", "What a horrible, miserable day"],
    layer="transformer.h.6", pooling="mean",
)
inspector.steering.generate("The food was", sentiment, scale=-0.1, relative=True)
```

| Model | Completion of “The food was” |
|:---|:---|
| **GPT-2** | delicious, and the service was great. I ordered the chicken and the fries. |
| **GPT-2, steered to negative** | so bad, I had to go to my house. |

### Sparse autoencoders

Train a sparse autoencoder on your own text to split a layer into readable
features. Then attach it, and its features work like any other layer of the
network.

```python
# Train and evaluate
sae = inspector.sae.train(texts, layer=6, n_features=3072, steps=300)
inspector.sae.evaluate(sae, held_out)
inspector.sae.explain(sae, texts).to_html("features.html")

# Attach, then find and edit the features behind a prediction
inspector.attach(sae, "sae")
inspector.sae.attribute("sae", "The capital of France is").show()
with inspector.intervene({"sae": Zero(dims=[42])}):
    inspector.generate("The capital of France is")
```

<img alt="A sparse autoencoder trained on GPT-2 layer 6: 97.3% of loss recovered, 70.1% of variance explained, 32 features active per token. Example features respond to names of people, forms of the word grow, and the word be after to." src="docs/assets/features.svg" width="100%">

This autoencoder has 3,072 features and trained in about two minutes on a laptop
CPU. Transcoders and your own model designs use the same workflow. NNDbg includes
no pre-trained autoencoders: you train them on your own data.

### Command line

Run the common analyses without writing Python:

```bash
nndbg lens gpt2 "The Eiffel Tower is in the city of" --target " Paris" -o lens.png
```

| Command | Purpose |
|:---|:---|
| `nndbg summary` | Show a model's size and structure |
| `nndbg layers` | List the layer names |
| `nndbg lens` | Read the prediction at every layer |
| `nndbg attribute` | Score each input token |
| `nndbg trace` | Run a causal trace over layers and tokens, or over attention heads |
| `nndbg train-sae` | Train a sparse autoencoder or transcoder from a text file or dataset |

## Analysis modules

<table>
  <tr>
    <th></th>
    <th align="left">Module</th>
    <th align="left">Purpose</th>
    <th align="left">Methods</th>
  </tr>
  <tr>
    <td rowspan="6" align="center"><img alt="" src="docs/assets/icon-inspect.svg" width="28"><br><b>Inspect</b></td>
    <td><code>inspector.lens</code></td>
    <td>Read predictions between layers</td>
    <td>Logit lens, Jacobian lens (experimental)</td>
  </tr>
  <tr>
    <td><code>inspector.probing</code></td>
    <td>Locate where a concept is stored</td>
    <td>Linear, SVM and MLP probes</td>
  </tr>
  <tr>
    <td><code>inspector.attention</code></td>
    <td>Visualize attention heads</td>
    <td>Head maps, rollout, entropy</td>
  </tr>
  <tr>
    <td><code>inspector.neurons</code></td>
    <td>Profile individual neurons</td>
    <td>Activation statistics, dead neurons, top examples</td>
  </tr>
  <tr>
    <td><code>inspector.geometry</code></td>
    <td>Compare layers or whole models</td>
    <td>Debiased CKA, PCA, UMAP</td>
  </tr>
  <tr>
    <td><code>inspector.latent</code></td>
    <td>Detect unusual activations</td>
    <td>Variational autoencoder</td>
  </tr>
  <tr>
    <td rowspan="2" align="center"><img alt="" src="docs/assets/icon-explain.svg" width="28"><br><b>Explain</b></td>
    <td><code>inspector.patching</code></td>
    <td>Find the cause of an output</td>
    <td>Causal tracing, head patching, attribution patching, mean ablation</td>
  </tr>
  <tr>
    <td><code>inspector.attribution</code></td>
    <td>Score the influence of each input</td>
    <td>Integrated Gradients, SmoothGrad, gradient × input, saliency, Grad-CAM</td>
  </tr>
  <tr>
    <td rowspan="3" align="center"><img alt="" src="docs/assets/icon-intervene.svg" width="28"><br><b>Intervene</b></td>
    <td><code>inspector.intervene</code></td>
    <td>Edit activations while the model runs</td>
    <td>Zero, scale, add, replace, project, or any function</td>
  </tr>
  <tr>
    <td><code>inspector.steering</code></td>
    <td>Push behavior in a chosen direction</td>
    <td>Contrastive steering vectors, strength sweeps</td>
  </tr>
  <tr>
    <td><code>inspector.erasure</code></td>
    <td>Remove a concept from a layer</td>
    <td>LEACE, INLP</td>
  </tr>
  <tr>
    <td rowspan="2" align="center"><img alt="" src="docs/assets/icon-train.svg" width="28"><br><b>Train</b></td>
    <td><code>inspector.sae</code></td>
    <td>Learn the features of a layer</td>
    <td>Sparse autoencoders, transcoders</td>
  </tr>
  <tr>
    <td><code>inspector.fit</code></td>
    <td>Train a model of your own design</td>
    <td>Any <code>ActivationModel</code> subclass</td>
  </tr>
</table>

## Supported models

| Type | Models |
|:---|:---|
| **Language models** | GPT-2, GPT-NeoX, OPT, Llama, Mistral, Qwen2, Qwen3, Gemma, Gemma 2, Phi-3 |
| **Encoders** | BERT, RoBERTa, DistilBERT |
| **Custom networks** | Any `torch.nn.Module`, for analyses that don't need transformer layers |

NNDbg detects the listed families automatically. Add any other transformer with
[`register_architecture`](docs/EXTENDING.md).

## Validation

Every push runs more than 190 automated tests on Python 3.10, 3.11, 3.12 and 3.13, including
all 13 model families above. These results were measured on GPT-2 small:

| Method | Test | Result |
|:---|:---|:---|
| **Causal tracing** | Restore layer 9 at the last token | Original answer fully recovered |
| **Concept erasure** | Remove sentiment with LEACE, 120 held-out sentences | Probe accuracy falls from 80.8% to 50.0%, which is chance |
| **Sparse autoencoder** | Run GPT-2 on the reconstruction of layer 6, held-out text | 97.3% of the loss recovered |

> [!NOTE]
> NNDbg is in alpha, so interfaces may change between minor versions. It is
> tested on CPU. GPU and quantized models have not been validated yet.

## Documentation

<table>
  <tr>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-guide.svg" width="32"><br>
      <b><a href="docs/GUIDE.md">Usage guide</a></b><br>
      Working code for every analysis module.
    </td>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-train.svg" width="32"><br>
      <b><a href="docs/TRAINING.md">Training guide</a></b><br>
      Train, evaluate, attach and use your own models.
    </td>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-extend.svg" width="32"><br>
      <b><a href="docs/EXTENDING.md">Customization</a></b><br>
      Custom metrics, edits, architectures and plugins.
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-example.svg" width="32"><br>
      <b><a href="examples/README.md">Worked example</a></b><br>
      Find and remove sentiment in GPT-2, step by step.
    </td>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-compare.svg" width="32"><br>
      <b><a href="docs/COMPARISON.md">Comparison</a></b><br>
      How NNDbg relates to TransformerLens, SAELens and Captum.
    </td>
    <td width="33%" valign="top">
      <img alt="" src="docs/assets/icon-roadmap.svg" width="32"><br>
      <b><a href="docs/ROADMAP.md">Roadmap</a></b><br>
      Next: faster training, more model types and feature circuits.
    </td>
  </tr>
</table>

## Contributing

Bug reports, feature requests and pull requests are welcome. For larger changes,
please [open an issue](https://github.com/Darsh-Nandu/neural-network-debugger/issues)
first.

```bash
git clone https://github.com/Darsh-Nandu/neural-network-debugger
cd neural-network-debugger
pip install -e ".[dev]"
ruff check nndbg tests
pytest
```

## Citation

```bibtex
@software{nndbg,
  author  = {Nandu, Darsh},
  title   = {{NNDbg}: Interpretability and debugging for neural networks},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/Darsh-Nandu/neural-network-debugger}
}
```

## License

NNDbg is released under the [MIT License](LICENSE.md).
