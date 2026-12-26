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

## Quickstart

Requires Python 3.10+ and PyTorch 2.1+.

```bash
pip install git+https://github.com/Darsh-Nandu/neural-network-debugger
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from nndbg import Inspector

model = AutoModelForCausalLM.from_pretrained("gpt2")
inspector = Inspector(model, AutoTokenizer.from_pretrained("gpt2"))

# What would the model say at each layer?
result = inspector.lens.logit("The Eiffel Tower is in the city of", target=" Paris")
result.plot()
result.save("lens.json")
```

## See inside a real model

<p align="center">
  <img alt="Two analyses of GPT-2. Left: a causal trace showing that the answer Berlin comes from the landmark's name in early layers and from the last token in late layers. Right: three sparse autoencoder features, which respond to names of people, to forms of the word grow, and to the word be after to." src="docs/assets/results.svg" width="100%">
</p>

Both results are from GPT-2. The features come from a sparse autoencoder trained
with NNDbg on a laptop CPU; running GPT-2 on its reconstruction keeps 97% of
what the layer contributes.

### Find the cause of an answer

```python
inspector.patching.causal_trace(
    clean="The Brandenburg Gate is in the city of",
    corrupted="The Golden Gate Bridge is in the city of",
).plot()
```

### Change the model while it runs

```python
from nndbg import Scale, Zero

with inspector.intervene({"transformer.h.5.mlp": Zero(), "transformer.h.8.attn": Scale(0.5)}):
    inspector.generate("The capital of France is")
```

### Train a sparse autoencoder and use it

```python
sae = inspector.sae.train(texts, layer=6, n_features=3072, steps=300)
inspector.sae.evaluate(sae, held_out)

inspector.attach(sae, "sae")                                        # features become a layer
inspector.sae.attribute("sae", "The capital of France is").show()   # which ones caused this?
with inspector.intervene({"sae": Zero(dims=[42])}):                 # switch one off
    inspector.generate("The capital of France is")
```

You train every model yourself: NNDbg ships no pre-trained ones. See the
[training guide](docs/TRAINING.md).

### Command line

```bash
nndbg lens gpt2 "The Eiffel Tower is in the city of" --target " Paris" -o lens.png
nndbg attribute gpt2 "The capital of France is"
nndbg train-sae gpt2 corpus.txt --layer 6 -o sae.pt --report features.html
```

## Analyses

| Module | Purpose | Methods |
|:---|:---|:---|
| `lens` | Decode intermediate predictions | Logit lens, Jacobian lens (experimental) |
| `patching` | Find the parts that cause an output | Causal tracing, head and attribution patching, mean ablation |
| `attribution` | Score each input | Integrated Gradients, SmoothGrad, gradient × input, saliency, Grad-CAM |
| `attention` | Inspect attention | Per-head maps, rollout, entropy |
| `probing` | Locate a concept | Linear, SVM and MLP probes with cross-validation |
| `steering` | Push behavior in a direction | Contrastive steering vectors |
| `erasure` | Remove a concept | LEACE, INLP |
| `sae` | Split a layer into features | Sparse autoencoders, transcoders |
| `geometry` | Compare layers and models | Debiased CKA, PCA, UMAP |
| `neurons` | Study single neurons | Activation statistics, dead neurons, top examples |
| `latent` | Spot unusual activations | Variational autoencoder, anomaly detection |

The [documentation](docs/GUIDE.md) has code for each one.

## Supported models

| Type | Families covered by the test suite |
|:---|:---|
| **Language models** | GPT-2, GPT-NeoX, OPT, Llama, Mistral, Qwen2, Qwen3, Gemma, Gemma 2, Phi-3 |
| **Encoders** | BERT, RoBERTa, DistilBERT |
| **Anything else** | Any `torch.nn.Module`, for analyses that don't need transformer layers |

Other transformers can be added with [`register_architecture`](docs/EXTENDING.md).

## Project status

NNDbg is in alpha: interfaces may change between minor versions, and the
[changelog](CHANGELOG.md) lists every breaking change. It is tested on CPU; GPU
and quantized models have not been validated yet. See the
[roadmap](docs/ROADMAP.md) for what comes next, and the
[comparison](docs/COMPARISON.md) for how it relates to TransformerLens, SAELens
and Captum.

## Contributing

Bug reports, ideas and pull requests are welcome in
[issues](https://github.com/Darsh-Nandu/neural-network-debugger/issues).

```bash
git clone https://github.com/Darsh-Nandu/neural-network-debugger
cd neural-network-debugger
pip install -e ".[dev]"
ruff check nndbg tests && pytest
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

Released under the [MIT License](LICENSE.md).
