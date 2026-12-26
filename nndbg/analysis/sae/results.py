"""Result types for the sparse-autoencoder analysis plane."""
from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

import torch

from nndbg.core.results import Result


@dataclass
class SAEResult(Result):
    """Decomposition of a layer's activations into sparse features."""

    feature_activations: torch.Tensor  # (n_samples, n_features)
    reconstruction: torch.Tensor       # (n_samples, hidden_dim)
    reconstruction_loss: float
    sparsity: float                    # fraction of (sample, feature) entries that are ~0
    layer: str
    loss_history: list[float]

    @property
    def active_features(self) -> torch.Tensor:
        """Boolean mask of which features fired at least once."""
        return (self.feature_activations.abs() > 1e-6).any(dim=0)

    def top_features(self, k: int = 10) -> list[int]:
        """Indices of the ``k`` features with the highest mean activation."""
        mean_acts = self.feature_activations.abs().mean(dim=0)
        k = min(k, mean_acts.numel())
        return mean_acts.topk(k).indices.tolist()

    def plot(self, k: int = 20, ax=None):
        from nndbg.viz.plotting import bar

        top = self.top_features(k)
        vals = self.feature_activations[:, top].abs().mean(dim=0).numpy()
        return bar(
            [str(i) for i in top],
            vals,
            title=f"SAE top-{len(top)} features — {self.layer}",
            xlabel="feature index",
            ylabel="mean |activation|",
            ax=ax,
        )

    def plot_training(self, ax=None):
        from nndbg.viz.plotting import line

        return line(
            list(range(1, len(self.loss_history) + 1)),
            {"loss": self.loss_history},
            title=f"SAE training loss — {self.layer}",
            xlabel="log entry",
            ylabel="training loss",
            ax=ax,
        )

    def plotly(self, k: int = 20):
        from nndbg.viz.plotly_backend import bar

        top = self.top_features(k)
        vals = self.feature_activations[:, top].abs().mean(dim=0).tolist()
        return bar([str(i) for i in top], vals, title=f"SAE top-{len(top)} features — {self.layer}")

    def __repr__(self) -> str:
        n_active = int(self.active_features.sum())
        n_total = self.feature_activations.shape[1]
        return (
            f"SAEResult(layer={self.layer!r}, recon_loss={self.reconstruction_loss:.4f}, "
            f"sparsity={self.sparsity:.3f}, active_features={n_active}/{n_total})"
        )


@dataclass
class SAEEvaluation(Result):
    """Quality of a sparse autoencoder or transcoder on held-out text."""

    layer: str
    n_tokens: int
    explained_variance: float  # 1.0 = perfect reconstruction, 0.0 = no better than the mean
    l0: float  # active features per token
    dead_fraction: float  # features that never fired on this text
    feature_density: torch.Tensor  # share of tokens each feature is active on
    loss_clean: float | None  # next-token loss of the untouched network
    loss_spliced: float | None  # ... with the reconstruction in place of the layer's output
    loss_ablated: float | None  # ... with the layer's output deleted
    loss_recovered: float | None

    def plot(self, ax=None):
        """Histogram of how often features fire (log scale)."""
        import matplotlib.pyplot as plt

        from nndbg.viz.style import PALETTE, apply_style

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 3.5), dpi=110)
        alive = self.feature_density[self.feature_density > 0]
        ax.hist(alive.log10().numpy(), bins=50, color=PALETTE[0])
        ax.set_xlabel("log10(share of tokens a feature is active on)")
        ax.set_ylabel("features")
        ax.set_title(f"Feature density — {self.layer} ({self.dead_fraction:.1%} never fired)")
        apply_style(ax)
        ax.figure.tight_layout()
        return ax

    def __repr__(self) -> str:
        recovered = "n/a" if self.loss_recovered is None else f"{self.loss_recovered:.1%}"
        return (
            f"SAEEvaluation({self.layer}, tokens={self.n_tokens:,}, explained_variance={self.explained_variance:.1%}, "
            f"l0={self.l0:.1f}, never_fired={self.dead_fraction:.1%}, loss_recovered={recovered})"
        )


@dataclass
class FeatureAttribution(Result):
    """How much each active feature contributed to a prediction.

    ``positions``, ``features``, ``scores`` and ``activations`` are parallel:
    one entry per feature active at a token.
    """

    layer: str
    tokens: list[str] | None
    target: int
    metric: str
    value: float  # the metric, untouched
    positions: torch.Tensor
    features: torch.Tensor
    scores: torch.Tensor
    activations: torch.Tensor

    def top(self, k: int = 10) -> list[tuple[int, float]]:
        """The ``k`` features with the largest total effect over all tokens,
        as ``(feature, score)``. Negative scores argue against the target."""
        ids, index = self.features.unique(return_inverse=True)
        totals = torch.zeros(len(ids)).index_add_(0, index, self.scores.float())
        order = totals.abs().argsort(descending=True)[:k]
        return [(int(ids[i]), float(totals[i])) for i in order]

    def show(self, k: int = 10) -> None:
        """Print the strongest features and the token each acts at most."""
        from nndbg.utils.console import console

        console.print(f"{self.metric} = {self.value:.3f}; features of {self.layer} by effect:", highlight=False)
        for feature, score in self.top(k):
            mine = self.features == feature
            at = int(self.positions[mine][self.scores[mine].abs().argmax()])
            token = f" {self.tokens[at]!r}" if self.tokens else ""
            console.print(f"  feature {feature:<7} {score:>+8.3f}   mostly at token {at}{token}", highlight=False, markup=False)

    def plot(self, k: int = 15, ax=None):
        from nndbg.viz.plotting import bar

        top = self.top(k)
        return bar(
            [str(f) for f, _ in top], [s for _, s in top], title=f"Feature attribution — {self.layer}",
            xlabel="feature", ylabel=f"effect on {self.metric}", ax=ax,
        )

    def __repr__(self) -> str:
        return f"FeatureAttribution({self.layer}, target={self.target}, top={self.top(3)})"


@dataclass
class FeatureReport(Result):
    """What features respond to, and what they make the network say."""

    layer: str
    features: list[int]
    density: list[float]  # share of tokens each feature is active on
    max_activation: list[float]
    passages: list[list[list[list]]]  # feature -> passage -> [token, activation]
    promotes: list[list[str]] | None  # next tokens each feature pushes towards

    def show(self, limit: int = 10) -> None:
        """Print features with the activating tokens highlighted."""
        from rich.text import Text

        from nndbg.utils.console import console

        for i, feature in enumerate(self.features[:limit]):
            console.print(
                Text(f"Feature {feature}", style="bold cyan").append(
                    f"   active on {self.density[i]:.2%} of tokens, max {self.max_activation[i]:.1f}", style="dim"
                )
            )
            if self.promotes:
                console.print(Text("  promotes ", style="dim").append(" ".join(repr(t) for t in self.promotes[i])))
            for passage in self.passages[i]:
                line = Text("  ")
                for token, value in passage:
                    strength = value / max(self.max_activation[i], 1e-9)
                    style = "bold black on yellow" if strength > 0.5 else "yellow" if strength > 0 else ""
                    line.append(token.replace("\n", "\\n"), style=style)
                console.print(line, soft_wrap=True)

    def to_html(self, path: str | Path) -> Path:
        """Write a self-contained page to browse or share."""
        cards = []
        for i, feature in enumerate(self.features):
            top = max(self.max_activation[i], 1e-9)
            rows = "".join(
                "<p>" + "".join(
                    f'<span style="background:rgba(245,158,11,{min(1.0, value / top):.2f})" '
                    f'title="{value:.2f}">{html.escape(token)}</span>'
                    for token, value in passage
                ) + "</p>"
                for passage in self.passages[i]
            )
            promotes = ""
            if self.promotes:
                words = " ".join(f"<code>{html.escape(t)}</code>" for t in self.promotes[i])
                promotes = f"<div class=meta>Pushes the next token towards {words}</div>"
            cards.append(
                f"<section><h2>Feature {feature}</h2><div class=meta>Active on {self.density[i]:.2%} of tokens, "
                f"strongest activation {self.max_activation[i]:.1f}</div>{promotes}{rows}</section>"
            )
        title = f"Features of {html.escape(self.layer)}"
        path = Path(path)
        path.write_text(_PAGE.format(title=title, count=len(self.features), cards="".join(cards)), encoding="utf-8")
        return path

    def __repr__(self) -> str:
        return f"FeatureReport({self.layer}, features={self.features})"


_PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title}</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font: 15px/1.5 system-ui, sans-serif; max-width: 860px; margin: 2rem auto; padding: 0 1rem; }}
section {{ border-top: 1px solid #8884; padding: .5rem 0 1rem; }}
h2 {{ font-size: 1.05rem; margin: .5rem 0 0; }}
p {{ margin: .4rem 0; white-space: pre-wrap; overflow-wrap: anywhere; }}
.meta {{ color: #888; font-size: .85rem; }}
code {{ background: #8882; padding: 0 .3em; border-radius: 3px; white-space: pre; }}
span {{ border-radius: 3px; }}
</style>
<h1>{title}</h1>
<div class="meta">{count} features. Darker highlight = stronger activation; hover a token for its value.</div>
{cards}
</html>
"""
