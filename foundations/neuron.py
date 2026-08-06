import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        # Calculate pre-activation value
        z = np.dot(x, w) + b
        
        # Apply selected activation function
        if activation == "sigmoid":
            ans = 1 / (1 + np.exp(-z))
        elif activation == "relu":
            ans = max(0.0, float(z))
        else:
            raise ValueError(f"Unsupported activation function: {activation}")
            
        return round(float(ans), 5)