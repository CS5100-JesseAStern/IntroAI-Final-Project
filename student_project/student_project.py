# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    raise NotImplementedError(
        "load_data() is not implemented. Please load 'student-mat-mini.csv' (repo root) "
        "or 'datasets/student-mat-mini.csv' and return a pandas DataFrame. "
        "See scripts/generate_mini_dataset.py for generating the mini CSV."
    )


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    raise NotImplementedError("summary_stats() not implemented. Compute mean_G3 and median_absences.")


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    raise NotImplementedError("compute_correlations() not implemented. Return df.corr(numeric_only=True).")


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    raise NotImplementedError("preprocess_data(df) not implemented. See docstring for expected contract.")


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    model = Pipeline([("classifier", GradientBoostingClassifier())])
    # The correct implementation should construct and include a named "preprocessor"
    # and call model.fit(X_train, y_train) before returning.
    raise NotImplementedError(
        "train_gb_pipeline() not implemented. Build a pipeline with a 'preprocessor' step and fit it."
    )


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
# only needs numeric X and labels y so it does not depend on sections a and b
# once preprocess_data works use:
# proc = preprocess_data(load_data())
# X = proc.drop(columns=["at_risk"]).values
# y = proc["at_risk"].values

# gini impurity measures how mixed the labels are where zero means pure
def gini(y):
    if len(y) == 0:
        return 0.0
    impurity = 1.0
    for label in np.unique(y):
        p = np.mean(y == label)
        impurity -= p ** 2
    return impurity

class DecisionTree:
    # max_features is how many features to try per split where none means all
    def __init__(self, max_depth=None, min_samples_split=2, max_features=None, random_state=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.tree = None

    # convert inputs to arrays then grow the tree from the root
    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.rng = np.random.default_rng(self.random_state)
        self.tree = self.build(X, y, depth=0)
        return self

    # a leaf stores label counts and predicts the most common label
    def make_leaf(self, y):
        counts = {}
        for label in np.unique(y):
            counts[label] = int(np.sum(y == label))
        prediction = max(counts, key=counts.get)
        return {"leaf": True, "counts": counts, "prediction": prediction}

    # split recursively until max depth or a pure node or no valid split
    def build(self, X, y, depth):
        if self.max_depth is not None and depth >= self.max_depth:
            return self.make_leaf(y)
        if len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            return self.make_leaf(y)

        feature, threshold = self.best_split(X, y)
        if feature is None:
            return self.make_leaf(y)

        left = X[:, feature] <= threshold
        return {
            "leaf": False,
            "feature": feature,
            "threshold": threshold,
            "left": self.build(X[left], y[left], depth + 1),
            "right": self.build(X[~left], y[~left], depth + 1),
        }

    # try midpoints between neighboring values and keep the lowest weighted gini
    # zero gain splits are allowed so patterns like xor can still be learned
    def best_split(self, X, y):
        n_samples, n_features = X.shape
        if self.max_features is None:
            n_try = n_features
        elif self.max_features == "sqrt":
            n_try = max(1, int(np.sqrt(n_features)))
        else:
            n_try = min(n_features, int(self.max_features))
        features = self.rng.choice(n_features, size=n_try, replace=False)

        best_feature, best_threshold, best_score = None, None, np.inf
        for feature in features:
            values = np.unique(X[:, feature])
            for i in range(len(values) - 1):
                threshold = (values[i] + values[i + 1]) / 2
                left = X[:, feature] <= threshold
                right = ~left
                score = (np.sum(left) * gini(y[left]) + np.sum(right) * gini(y[right])) / n_samples
                if score < best_score - 1e-12:
                    best_feature, best_threshold, best_score = feature, threshold, score

        # reject the split if it makes the node more mixed
        if best_feature is None or best_score > gini(y) + 1e-12:
            return None, None
        return best_feature, best_threshold

    # walk down from the root until reaching a leaf
    def find_leaf(self, x):
        node = self.tree
        while not node["leaf"]:
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node

    # predict one label per row
    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        X = np.asarray(X, dtype=float)
        return np.array([self.find_leaf(x)["prediction"] for x in X])

    # class probability is that class's share of the leaf
    def predict_proba(self, X, classes=None):
        if classes is None:
            classes = self.classes_
        X = np.asarray(X, dtype=float)
        probs = []
        for x in X:
            counts = self.find_leaf(x)["counts"]
            total = sum(counts.values())
            probs.append([counts.get(c, 0) / total for c in classes])
        return np.array(probs)


class RandomForest:
    # sample_size is rows per bootstrap sample where none means len(X)
    # max_features defaults to none because sqrt was too noisy with only 5 trees
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42,
                 max_features=None, min_samples_split=2):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.trees = []

    # bagging where each tree trains on rows drawn with replacement
    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_samples = len(X)
        sample_size = n_samples if self.sample_size is None else int(self.sample_size)
        rng = np.random.default_rng(self.random_state)

        self.classes_ = np.unique(y)
        self.trees = []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, n_samples, size=sample_size)
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                random_state=int(rng.integers(0, 2**31 - 1)),
            )
            tree.fit(X[rows], y[rows])
            self.trees.append(tree)
        return self

    # majority vote where every tree votes and the most common label wins
    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        X = np.asarray(X, dtype=float)
        tree_predictions = [tree.predict(X) for tree in self.trees]
        predictions = []
        for row in range(len(X)):
            votes = [preds[row] for preds in tree_predictions]
            predictions.append(Counter(votes).most_common(1)[0][0])
        return np.array(predictions)

    # average the trees' probabilities and use [:, 1] for roc auc
    def predict_proba(self, X):
        probs = [tree.predict_proba(X, classes=self.classes_) for tree in self.trees]
        return np.mean(probs, axis=0)
