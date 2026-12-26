"""ProbingAnalyzer — answers "where is concept X encoded?" via linear probes."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from nndbg.analysis.probing.results import ProbeResult
from nndbg.core.collect import Pooling

if TYPE_CHECKING:
    from nndbg.inspector import Inspector


class ProbingAnalyzer:
    """Trains a probe per layer to test whether a concept is linearly
    decodable from that layer's representation.

    Example::

        dataset = [(tokenizer(text, return_tensors="pt")["input_ids"], label)
                   for text, label in examples]
        result = inspector.probing.fit(dataset, concept="sentiment")
        result.plot()
    """

    def __init__(self, inspector: Inspector) -> None:
        self._inspector = inspector

    def fit(
        self,
        dataset: Sequence[tuple[torch.Tensor, object]],
        *,
        concept: str,
        layers: list[str] | None = None,
        pooling: Pooling = "last",
        cv: int = 5,
        max_iter: int = 1000,
        method: str | Callable[[], object] = "logistic",
        standardize: bool = False,
        control: bool = False,
    ) -> ProbeResult:
        """Train a cross-validated probe at every requested layer and report
        accuracy per layer.

        Args:
            dataset: ``(input_ids, label)`` pairs. Needs at least 2 examples
                per class (``cv`` is shrunk automatically if the smallest
                class has fewer than ``cv`` examples).
            concept: a name for what this probe is testing, used in plots.
            layers: layer names to probe (see ``inspector.layers()``).
                Defaults to every block of a transformer.
            pooling: how to collapse the sequence dimension before probing
                — ``"last"``, ``"mean"``, or ``"first"`` token.
            cv: number of cross-validation folds.
            max_iter: maximum iterations for the classifier's solver.
            method: probe classifier to use:
                ``"logistic"`` (default) — logistic regression, fast,
                well-calibrated, interpretable weight vector.
                ``"svm"`` — linear SVM, good margin, no probability output.
                ``"mlp"`` — 1-hidden-layer MLP (64 units), detects nonlinear
                structure but slower and harder to interpret.
                A function returning an unfitted scikit-learn classifier
                also works.
            standardize: scale each hidden dimension to unit variance first
                (fitted inside each fold). Often converges faster.
            control: also probe for *shuffled* labels (Hewitt & Liang 2019).
                A probe that beats its control only slightly is memorizing,
                not reading the representation. Doubles the probing time.
        """
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.preprocessing import LabelEncoder

        inspector = self._inspector

        inputs = [item[0] for item in dataset]
        raw_labels = [item[1] for item in dataset]
        encoder = LabelEncoder()
        y = encoder.fit_transform(raw_labels)

        if len(np.unique(y)) < 2:
            raise ValueError("Probing needs at least 2 distinct label values in the dataset.")
        min_class_count = int(np.bincount(y).min())
        if min_class_count < 2:
            raise ValueError("Each class needs at least 2 examples to cross-validate a probe.")
        cv = max(2, min(cv, min_class_count))

        activations = inspector.collect(inputs, layers, pooling=pooling)
        layer_names = list(activations)

        clf_factory = _make_clf_factory(method, max_iter)
        if standardize:
            clf_factory = _standardized(clf_factory)
        shuffled = np.random.default_rng(0).permutation(y)
        accuracies, stds, control_accuracies = [], [], []
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=0)
        for name in layer_names:
            X = activations[name].float().numpy()
            scores = cross_val_score(clf_factory(), X, y, cv=splitter)
            accuracies.append(float(scores.mean()))
            stds.append(float(scores.std()))
            if control:
                control_scores = cross_val_score(clf_factory(), X, shuffled, cv=splitter)
                control_accuracies.append(float(control_scores.mean()))

        return ProbeResult(
            concept=concept,
            layers=layer_names,
            accuracy=accuracies,
            std=stds,
            n_samples=len(dataset),
            n_classes=len(encoder.classes_),
            method=method if isinstance(method, str) else getattr(method, "__name__", "custom"),
            chance=float(np.bincount(y).max() / len(y)),
            control=control_accuracies or None,
        )


def _standardized(factory):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return lambda: make_pipeline(StandardScaler(), factory())


def _make_clf_factory(method, max_iter: int):
    if callable(method):
        return method
    if method == "logistic":
        from sklearn.linear_model import LogisticRegression

        return lambda: LogisticRegression(max_iter=max_iter)
    if method == "svm":
        from sklearn.svm import LinearSVC

        return lambda: LinearSVC(max_iter=max_iter, dual="auto")
    if method == "mlp":
        from sklearn.neural_network import MLPClassifier

        return lambda: MLPClassifier(hidden_layer_sizes=(64,), max_iter=max_iter, random_state=0)
    raise ValueError(f"method must be 'logistic', 'svm', or 'mlp'; got {method!r}")
