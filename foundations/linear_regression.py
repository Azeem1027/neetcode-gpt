import numpy as np
from numpy.typing import NDArray

class Solution:

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        # X is (n, m), weights is (m,) -> return (n,) predictions
        ans=np.dot(X,weights)
        return np.round(ans,5)
        # Round to 5 decimal places
        pass

    def get_error(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]) -> float:
        ans=np.mean((model_prediction-ground_truth)**2)
        # Compute mean squared error between predictions and ground truth
        return round(float(ans),5)
        # Round to 5 decimal places
        pass
