# NNDbg compared with other interpretability tools

Written December 2026 for v0.3.0. It compares published documentation, not
benchmarks. Versions of other tools are the ones seen on that date.
"Comparable" is our judgement from features, not a measured result.

## The field

| Tool | What it is best at |
|---|---|
| [circuit-tracer](https://pypi.org/project/circuit-tracer/) 0.5.5, from the Anthropic Fellows program | Attribution graphs: which transcoder features caused an output, through which other features. Has a CLI, CPU/disk offload and a graph viewer |
| [Neuronpedia](https://www.neuronpedia.org), partner for Anthropic's releases | Hosted explorer for features, circuit graphs, [Jacobian lens](https://transformer-circuits.pub/2026/workspace/) readouts and [natural language autoencoders](https://www.anthropic.com/research/natural-language-autoencoders) |
| [TransformerLens](https://transformerlensorg.github.io/TransformerLens/content/news/release-3.0.html) 3.0 | Uniform hooks over 48 architecture families, with an adapter system for new ones |
| [nnsight](https://github.com/ndif-team/nnsight) | Reading and editing any module inside a `trace` block, including on very large hosted models |
| [Captum](https://captum.ai) | Attribution methods for any PyTorch model |
| [SAELens](https://pypi.org/project/sae-lens/) | Training, loading and evaluating sparse autoencoders, with many pre-trained ones |

NNDbg's niche is different: one object, many ready-made analyses on any PyTorch
model, and an easy path to **train your own** interpretability models and use
them inside the network. It ships no pre-trained ones.

## Capability by capability

| Capability | v0.2 | v0.3 | Best in the field |
|---|---|---|---|
| Probing, with control tasks | no controls | yes | comparable |
| Gradient attribution | had bugs, see below | yes | Captum has more methods |
| Activation patching | one cell per pass, one metric | batched; layers and heads; any metric; both directions | comparable |
| Attribution patching | – | yes | comparable |
| Logit lens | – | yes | comparable |
| Jacobian lens (Anthropic, July 2026) | – | experimental, you fit it yourself (see below) | pre-fitted lenses on Neuronpedia |
| Steering / persona vectors | – | yes | comparable |
| Concept erasure | INLP | INLP and LEACE | comparable |
| Custom interventions | whole-tensor replace only | composable; by position, neuron or head | nnsight and pyvene are more general |
| Custom analysis modules, metrics, architectures | – | yes, including pip-installable plugins | TransformerLens: architectures |
| Text input, batching, padding | – | yes | comparable |
| Command line | – | yes | circuit-tracer |
| Training sparse autoencoders | basic: one token per text, no saving | top-k, BatchTopK, ReLU; streaming; dead-feature revival; checkpoints | SAELens has more variants and large-scale experience |
| Training transcoders | – | yes | comparable |
| Training your own model types | – | yes, same trainer | not a focus elsewhere |
| Using a trained model in the network | – | attach it as a layer: probe, patch, edit, generate | comparable; circuit-tracer goes further with circuits |
| Feature reports and attribution | – | yes, for one layer | **Neuronpedia**, **circuit-tracer** |
| Pre-trained models | – | none, by design | SAELens, circuit-tracer, Neuronpedia |
| Feature circuits / attribution graphs | – | – | **circuit-tracer** |
| Interactive explorer | – | – | **Neuronpedia** |
| Models too big for one machine | – | `device_map` accepted, not tested on multi-GPU | **nnsight** |

The gaps in bold set the order of the [roadmap](ROADMAP.md).

**About the Jacobian lens.** The implementation matches exact derivatives in our
tests. Fitted on only 16 short sentences, though, it ranked the right answer
*lower* than the plain logit lens in nearly every GPT-2 layer (8 factual prompts). Anthropic
fits on 1,000 prompts, and studies much larger models. Use the logit lens unless
you can fit properly.

## Problems found in v0.2 (all fixed in v0.3)

Found by running v0.2 on GPT-2 and synthetic data, and by reading the code.

| Problem | Effect |
|---|---|
| Probing and patching without `layers=` crashed on HuggingFace models | The README quick start raised `KeyError: 'transformer'` |
| CKA had no sample-size correction | Two layers of pure noise scored **0.94** similar (50 examples, 768 dimensions) |
| INLP reported accuracy on its own training examples | Reached **100%** on random labels, so it could not show that a concept was present |
| Integrated Gradients and SmoothGrad re-picked the target at every step | Gradients of up to 3 different tokens were averaged for one GPT-2 prompt |
| Integrated Gradients and gradient × input lost their sign | Evidence *against* a prediction looked like evidence for it |
| `mean_ablation` skipped positions beyond the shortest dataset input | They were reported as exactly 0, i.e. "unimportant" |
| Grad-CAM wrote gradients into the model's parameters | Could corrupt the next optimizer step when debugging during training |
| Dropout stayed on for models in training mode | Results were random |
| The attention plane switched the model to a slower backend for good | Every later call was affected |
