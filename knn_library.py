import numpy as np
from math import sqrt
from collections import Counter

class KNNClassifier:
    def __init__(self, k, metric):
        self.k = k
        self.metric = metric
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def _distance(self, a, b):
        if self.metric == "euclidean":
            return np.linalg.norm(a - b)
        elif self.metric == "manhattan":
            return np.sum(np.abs(a - b))
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def predict(self, test_point):
        distances = [self._distance(test_point, x) for x in self.X_train]
        k_indices = np.argsort(distances)[:self.k]
        k_labels = [self.y_train[i] for i in k_indices]
        max_dist = max(distances)
        # Confidence as fraction of majority
        most_common = Counter(k_labels).most_common(1)[0]
        pred_class = most_common[0]
        confidence = most_common[1] / self.k
        return pred_class, confidence, k_indices.tolist(), max_dist

def load_csv_features_labels(file_path):
    import csv
    with open(file_path, 'r', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        data = []
        for row in reader:
            converted_row = [float(x) for x in row[:-1]] + [row[-1]]
            data.append(converted_row)
    return header, data