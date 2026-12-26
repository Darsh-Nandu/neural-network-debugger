# Roadmap

What is done, what comes next, and what NNDbg will not do. The order follows the
gaps found in the [comparison](COMPARISON.md) with other tools.

## Shipped in v0.3.0

- **Foundation** — text inputs, batching, architecture adapters, composable
  interventions, custom metrics, plugins, saveable results, a CLI.
- **New modules** — `lens` (logit and Jacobian lens) and `steering`.
- **Train and use your own models** — sparse autoencoders, transcoders and custom
  models from one call; attach them as layers; edit, explain and attribute.
- **Upgrades** — head patching, attribution patching, LEACE, probe controls,
  debiased CKA, held-out erasure accuracy.
- **Coverage** — 13 model families tested on Python 3.10 to 3.13.

## Next: deeper training (v0.4)

- **Activation recordings** — run the network over a corpus once, keep the
  activations on disk, and train many models on them. Running the network is
  the slowest part of training on a CPU.
- **Many layers at once** — train one model per layer in a single pass.
- **More model types** — JumpReLU, crosscoders (features shared between layers or
  between two models), tuned lens.
- **Sweeps** — compare sizes and sparsity levels, and pick the best trade-off.
- **Validate the Jacobian lens** at the paper's scale (1,000 prompts).

## Then: circuits and reports (v0.5)

- **Feature circuits** — with transcoders you trained on several layers, trace
  which features cause which, layer to layer.
- **HTML reports** — `nndbg report <model>` collects several analyses into one
  shareable, self-contained page.
- **Model diffing** — which layers, heads and features did fine-tuning change?

## Later

- **Scale** — tested multi-GPU and quantized paths.
- **Captum integration** — an opt-in `nndbg[captum]` extra behind the same
  `AttributionResult` interface.
- **Path patching, automated circuit discovery.**

## Explicitly out of scope

- Shipping or loading pre-trained SAEs, transcoders or similar models. NNDbg
  makes it easy to train and use your own.
