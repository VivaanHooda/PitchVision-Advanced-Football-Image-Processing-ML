from typing import List

import cv2
import numpy as np
from sklearn.cluster import KMeans


class TeamClassifier:
    """
    Classifies players into two teams using HSV jersey color histograms + KMeans.
    Much faster than vision-transformer-based approaches; sufficient for jersey
    color separation.
    """
    def __init__(self, device: str = 'cpu', batch_size: int = 32):
        self.cluster_model = KMeans(n_clusters=2, n_init=10)

    def extract_features(self, crops: List[np.ndarray]) -> np.ndarray:
        features = []
        for crop in crops:
            h = crop.shape[0]
            jersey = crop[:h // 2, :]  # top half = jersey, avoids shorts/legs
            hsv = cv2.cvtColor(jersey, cv2.COLOR_BGR2HSV)
            hist_h = cv2.calcHist([hsv], [0], None, [18], [0, 180]).flatten()
            hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
            feat = np.concatenate([hist_h, hist_s])
            feat = feat / (feat.sum() + 1e-6)
            features.append(feat)
        return np.array(features)

    def fit(self, crops: List[np.ndarray]) -> None:
        data = self.extract_features(crops)
        self.cluster_model.fit(data)

    def predict(self, crops: List[np.ndarray]) -> np.ndarray:
        if len(crops) == 0:
            return np.array([], dtype=int)
        data = self.extract_features(crops)
        return self.cluster_model.predict(data)
