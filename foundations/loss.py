import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # Avoid log(0) and log(1) issues
        eps = 1e-7
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        
        # Calculate negative mean loss
        loss = -np.mean(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))
        return float(np.round(loss, 4))

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # Avoid log(0) issues
        eps = 1e-7
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        
        # Sum loss over class features per sample, then average across all samples
        loss = -np.mean(np.sum(y_true * np.log(y_pred), axis=-1))
        return float(np.round(loss, 4))