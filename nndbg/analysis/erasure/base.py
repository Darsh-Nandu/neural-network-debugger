"""ErasureAnalyzer — causally remove a concept from a layer's representations.

- **LEACE** (Belrose et al. 2023): the closed-form edit that stops *every*
  linear classifier from finding the concept while changing the activations
  as little as possible. Start here.
- **INLP** (Ravfogel et al. 2020): train a linear probe, project out its
  direction, repeat until the probe fails. Shows how many directions carry the
  concept, but removes more than it needs to.

Both report probe accuracy on held-out examples. Accuracy on the training
examples says little: with fewer examples than hidden dimensions a linear
probe fits any labels, even random ones.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from nndbg.analysis.erasure.results import ErasureResult
from nndbg.core.collect import Pooling

if TYPE_CHECKING:
    from nndbg.inspector import Inspector


class ErasureAnalyzer:
    """Example::

        result = inspector.erasure.leace(dataset, concept="sentiment", layer="transformer.h.4")
        print(result)                       # held-out accuracy before and after
        erased = result.apply(activations)  # erase from stored activations

        # ... or erase inside the running model
        with inspector.intervene({result.layer: result.edit()}):
            inspector.logits("I love this movie")
    """

    def __init__(self, inspector: Inspector) -> None:
        self._inspector = inspector

    def leace(
        self,
        dataset: Sequence[tuple[object, object]],
        *,
        concept: str,
        layer: str,
        pooling: Pooling = "last",
        holdout: float = 0.2,
        max_iter: int = 1000,
    ) -> ErasureResult:
        """Erase ``concept`` in closed form (LEACE).

        Args:
            dataset: ``(input, label)`` pairs (same format as probing).
            concept: name of the concept being erased, used in plots.
            layer: layer whose activations to erase the concept from.
            holdout: fraction of examples kept out of the fit and used to
                measure accuracy; 0 to fit on everything.
            max_iter: max iterations of the probes that measure accuracy.
        """
        data = _Split(self._inspector, dataset, layer, pooling, holdout)
        X = data.X_train.astype(np.float64)
        Z = np.eye(data.n_classes)[data.y_train]
        mean = X.mean(0)
        Xc, Zc = X - mean, Z - Z.mean(0)

        # W whitens the activations; directions without variance are dropped.
        values, vectors = np.linalg.eigh(Xc.T @ Xc / len(X))
        keep = values > values.max() * len(values) * np.finfo(np.float64).eps
        root, basis = np.sqrt(values[keep]), vectors[:, keep]
        whitened_cov = (basis / root).T @ (Xc.T @ Zc / len(X))
        U, S, _ = np.linalg.svd(whitened_cov, full_matrices=False)
        U = U[:, S > S.max(initial=0) * 1e-8]
        # x -> x - W^+ U U' W (x - mean)
        P = np.eye(X.shape[1]) - (basis * root) @ U @ U.T @ (basis / root).T

        def erase(A: np.ndarray) -> np.ndarray:
            return (A - mean) @ P.T + mean

        before = data.probe(data.X_train, data.X_test, max_iter)
        after = data.probe(
            erase(data.X_train), None if data.X_test is None else erase(data.X_test), max_iter
        )
        return ErasureResult(
            concept=concept,
            layer=layer,
            projection=torch.from_numpy(P).float(),
            accuracy_trace=[before[0], after[0]],
            n_iters=1,
            method="leace",
            center=torch.from_numpy(mean).float(),
            test_accuracy_trace=None if before[1] is None else [before[1], after[1]],
            chance=data.chance,
        )

    def inlp(
        self,
        dataset: Sequence[tuple[object, object]],
        *,
        concept: str,
        layer: str,
        pooling: Pooling = "last",
        n_iters: int = 20,
        min_accuracy: float = 0.55,
        max_iter: int = 1000,
        holdout: float = 0.2,
    ) -> ErasureResult:
        """Run INLP to erase the linearly-decodable signal for ``concept``.

        Each iteration:
        1. Train a logistic-regression probe on the current (projected) X.
        2. If its accuracy on held-out examples (training examples when
           ``holdout=0``) is below ``min_accuracy``, stop — the concept is gone.
        3. Extract the probe's weight direction(s).
        4. Project those directions out of X (null-space projection).
        5. Accumulate the projection into the master matrix P.

        Args:
            dataset: ``(input_ids, label)`` pairs (same format as probing).
            concept: name of the concept being erased, used in plots.
            layer: layer whose activations to erase the concept from.
            n_iters: maximum number of projection iterations.
            min_accuracy: stop when probe accuracy drops below this
                (0.55 = slightly above chance for binary, adjust for more
                classes).
            max_iter: max iterations for each inner LogisticRegression fit.
            holdout: fraction of examples kept out of the fit to measure
                accuracy honestly; 0 to fit on everything.

        Returns:
            ErasureResult with the accumulated projection matrix and the
            accuracy decay curve.
        """
        from sklearn.linear_model import LogisticRegression

        data = _Split(self._inspector, dataset, layer, pooling, holdout)
        X, y, X_test = data.X_train, data.y_train, data.X_test
        d = X.shape[1]
        P = np.eye(d, dtype=np.float32)

        accuracy_trace: list[float] = []
        test_trace: list[float] = []
        actual_iters = 0

        for _ in range(n_iters):
            clf = LogisticRegression(max_iter=max_iter, solver="lbfgs")
            clf.fit(X, y)
            acc = float(clf.score(X, y))
            accuracy_trace.append(acc)
            if X_test is not None:
                acc = float(clf.score(X_test, data.y_test))
                test_trace.append(acc)
            if acc < min_accuracy:
                break

            # For binary (coef_ shape (1,d)) or multiclass ((n_classes,d)),
            # use SVD of the coefficient matrix to get the most-predictive
            # directions; remove one direction per iteration.
            W = clf.coef_  # (n_classes_or_1, d)
            if W.shape[0] == 1:
                w = W[0]
            else:
                # first right singular vector spans the most-predictive direction
                _, _, Vt = np.linalg.svd(W, full_matrices=False)
                w = Vt[0]

            w = w / (np.linalg.norm(w) + 1e-10)
            Pw = np.eye(d, dtype=np.float32) - np.outer(w, w)
            P = Pw @ P
            X = X @ Pw.T
            X_test = None if X_test is None else X_test @ Pw.T
            actual_iters += 1

        return ErasureResult(
            concept=concept,
            layer=layer,
            projection=torch.from_numpy(P),
            accuracy_trace=accuracy_trace,
            n_iters=actual_iters,
            method="inlp",
            test_accuracy_trace=test_trace or None,
            chance=data.chance,
        )


class _Split:
    """A layer's activations, split into training and held-out examples."""

    def __init__(self, inspector, dataset, layer, pooling, holdout: float) -> None:
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder

        if pooling == "tokens":
            raise ValueError("Erasure labels whole examples; choose a pooling that gives one row per example.")
        if not 0 <= holdout < 1:
            raise ValueError(f"holdout must be in [0, 1), got {holdout}")
        y = LabelEncoder().fit_transform([label for _, label in dataset])
        counts = np.bincount(y)
        if len(counts) < 2:
            raise ValueError("Erasure needs at least 2 distinct label values in the dataset.")
        X = inspector.collect([item for item, _ in dataset], [layer], pooling=pooling)[layer].float().numpy()

        self.n_classes = len(counts)
        self.chance = float(counts.max() / len(y))
        self.X_train, self.y_train, self.X_test, self.y_test = X, y, None, None
        n_test = round(holdout * len(y))
        if n_test >= len(counts) and counts.min() >= 2:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=n_test, stratify=y, random_state=0
            )

    def probe(self, X_train, X_test, max_iter: int) -> tuple[float, float | None]:
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(max_iter=max_iter).fit(X_train, self.y_train)
        train = float(clf.score(X_train, self.y_train))
        return train, None if X_test is None else float(clf.score(X_test, self.y_test))
