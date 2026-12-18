from typing import Protocol, Any
import numpy as np


class Predictor(Protocol):
    def predict(self, environment: Any) -> np.ndarray:
        """Return [rows,columns] probabilities using the artifact-bound feature schema/horizon."""
