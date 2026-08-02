import numpy as np
from numpy.typing import NDArray
import math

class Solution:
    
    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        
        # z is a 1D NumPy array

             ans= 1 / (1 + np.exp(-z))
             return np.round(ans, 5)
        

    def relu(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        
        return np.maximum(0, z) 
    
