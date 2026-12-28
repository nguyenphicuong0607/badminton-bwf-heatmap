from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


class MatrixMLP:
    """
    Pure-NumPy 2-layer Matrix Neural Network for pixel/feature classification:
      Z1 = X @ W1 + b1,  A1 = ReLU(Z1)
      Z2 = A1 @ W2 + b2, y_hat = sigmoid(Z2)
    Supports both training from scratch and function-preserving incremental warm-start training.
    """

    def __init__(self, in_dim: int = 8, hidden_dim: int = 16, seed: int = 42) -> None:
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        rng = np.random.default_rng(seed)

        self.W1 = rng.normal(0.0, np.sqrt(2.0 / self.in_dim), size=(self.in_dim, self.hidden_dim)).astype(
            np.float32
        )
        self.b1 = np.zeros((1, self.hidden_dim), dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / self.hidden_dim), size=(self.hidden_dim, 1)).astype(
            np.float32
        )
        self.b2 = np.zeros((1, 1), dtype=np.float32)

        self.mu = np.zeros((1, self.in_dim), dtype=np.float32)
        self.std = np.ones((1, self.in_dim), dtype=np.float32)
        self.is_fitted = False

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X.astype(np.float32, copy=False) - self.mu) / self.std

    def _rescale_first_layer_for_new_stats(self, new_mu: np.ndarray, new_std: np.ndarray) -> None:
        """
        Exact affine identity preserving Z1 = X_old @ W1 + b1 == X_new @ W1' + b1'
        when input standardization shifts from (mu_old, std_old) to (new_mu, new_std):
          W1' = diag(new_std / std_old) @ W1
          b1' = b1 + ((new_mu - mu_old) / std_old) @ W1
        """
        scale_ratio = (new_std / self.std).reshape(-1, 1)  # (in_dim, 1)
        shift_ratio = (new_mu - self.mu) / self.std        # (1, in_dim)
        self.b1 = (self.b1 + shift_ratio @ self.W1).astype(np.float32)
        self.W1 = (self.W1 * scale_ratio).astype(np.float32)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 0.25,
        epochs: int = 300,
        l2_reg: float = 1e-4,
        warm_start: bool = False,
    ) -> dict[str, float]:
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.in_dim:
            raise ValueError(f"Expected X of shape (N, {self.in_dim}), got {X_arr.shape}")
        if X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] == 0:
            raise ValueError("X and y must have identical non-zero sample count")

        new_mu = X_arr.mean(axis=0, keepdims=True).astype(np.float32)
        new_std = (X_arr.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)

        if warm_start and self.is_fitted:
            self._rescale_first_layer_for_new_stats(new_mu, new_std)

        self.mu = new_mu
        self.std = new_std
        Xn = self._standardize(X_arr)

        n = float(Xn.shape[0])
        eps = 1e-7
        final_loss = 0.0

        # Pure-NumPy momentum buffers for smooth multi-video convergence
        vW1 = np.zeros_like(self.W1)
        vb1 = np.zeros_like(self.b1)
        vW2 = np.zeros_like(self.W2)
        vb2 = np.zeros_like(self.b2)
        beta = 0.85

        for _ in range(int(epochs)):
            # Forward pass (matrix multiplication)
            Z1 = Xn @ self.W1 + self.b1
            A1 = np.maximum(0.0, Z1)
            Z2 = A1 @ self.W2 + self.b2
            y_hat = sigmoid(Z2)

            # Binary Cross-Entropy + L2 weight decay
            bce = -np.mean(y_arr * np.log(y_hat + eps) + (1.0 - y_arr) * np.log(1.0 - y_hat + eps))
            reg = 0.5 * l2_reg * (float(np.sum(self.W1 * self.W1)) + float(np.sum(self.W2 * self.W2)))
            final_loss = float(bce + reg)

            # Backward pass (matrix transpose gradients)
            dZ2 = (y_hat - y_arr) / n
            dW2 = A1.T @ dZ2 + l2_reg * self.W2
            db2 = np.sum(dZ2, axis=0, keepdims=True)

            dA1 = dZ2 @ self.W2.T
            dZ1 = dA1 * (Z1 > 0.0)
            dW1 = Xn.T @ dZ1 + l2_reg * self.W1
            db1 = np.sum(dZ1, axis=0, keepdims=True)

            # Momentum Gradient Descent update
            vW1 = beta * vW1 + (1.0 - beta) * dW1
            vb1 = beta * vb1 + (1.0 - beta) * db1
            vW2 = beta * vW2 + (1.0 - beta) * dW2
            vb2 = beta * vb2 + (1.0 - beta) * db2

            self.W1 -= learning_rate * vW1
            self.b1 -= learning_rate * vb1
            self.W2 -= learning_rate * vW2
            self.b2 -= learning_rate * vb2

        Z1 = Xn @ self.W1 + self.b1
        A1 = np.maximum(0.0, Z1)
        y_hat = sigmoid(A1 @ self.W2 + self.b2)
        final_acc = float(np.mean((y_hat >= 0.5) == (y_arr >= 0.5)))
        self.is_fitted = True
        return {"final_loss": final_loss, "train_accuracy": final_acc}

    def predict_proba(self, X: np.ndarray, chunk_size: int = 200_000) -> np.ndarray:
        """Predict probabilities in memory-friendly chunks for full HD / 4K images."""
        if not self.is_fitted:
            raise RuntimeError("MatrixMLP must be fitted or loaded before calling predict_proba.")
        X_arr = np.asarray(X, dtype=np.float32)
        n = X_arr.shape[0]
        if n <= chunk_size:
            Xn = self._standardize(X_arr)
            A1 = np.maximum(0.0, Xn @ self.W1 + self.b1)
            return sigmoid(A1 @ self.W2 + self.b2).ravel()

        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            Xn = self._standardize(X_arr[start:end])
            A1 = np.maximum(0.0, Xn @ self.W1 + self.b1)
            out[start:end] = sigmoid(A1 @ self.W2 + self.b2).ravel()
        return out

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "W1": self.W1,
            "b1": self.b1,
            "W2": self.W2,
            "b2": self.b2,
            "mu": self.mu,
            "std": self.std,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.W1 = np.asarray(state["W1"], dtype=np.float32)
        self.b1 = np.asarray(state["b1"], dtype=np.float32)
        self.W2 = np.asarray(state["W2"], dtype=np.float32)
        self.b2 = np.asarray(state["b2"], dtype=np.float32)
        self.mu = np.asarray(state["mu"], dtype=np.float32)
        self.std = np.asarray(state["std"], dtype=np.float32)
        self.in_dim = int(self.W1.shape[0])
        self.hidden_dim = int(self.W1.shape[1])
        self.is_fitted = True

    def save_npz(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = self.state_dict()
        if extra:
            payload.update(extra)
        np.savez_compressed(p, **payload)
        return p

    @classmethod
    def load_npz(cls, path: str | Path) -> tuple["MatrixMLP", dict[str, Any]]:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {p}")
        with np.load(p, allow_pickle=False) as data:
            state = {k: data[k] for k in ("W1", "b1", "W2", "b2", "mu", "std")}
            extra = {k: data[k] for k in data.files if k not in state}
        mlp = cls(in_dim=int(state["W1"].shape[0]), hidden_dim=int(state["W1"].shape[1]))
        mlp.load_state_dict(state)
        return mlp, extra
