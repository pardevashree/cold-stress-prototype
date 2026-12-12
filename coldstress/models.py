import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from coldstress.features import build_imputer


# Define a neural network with two hidden layers.
class ColdStressNet(nn.Module):
    def __init__(self, input_size, hidden_sizes):
        super().__init__()

        layers = []
        previous_size = input_size

        for size in hidden_sizes:
            layers.append(nn.Linear(previous_size, size))
            layers.append(nn.ReLU())
            previous_size = size

        layers.append(nn.Linear(previous_size, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# Make the PyTorch model compatible with sklearn pipelines.
class TorchClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        hidden_sizes=(32, 16),
        learning_rate=0.001,
        epochs=50,
        batch_size=64,
        seed=42,
    ):
        self.hidden_sizes = hidden_sizes
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    # Train the neural network.
    def fit(self, X, y):
        torch.manual_seed(self.seed)

        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        y = torch.tensor(np.asarray(y), dtype=torch.float32).reshape(-1, 1)

        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]

        self.model_ = ColdStressNet(X.shape[1], self.hidden_sizes)

        # Give more weight to the minority cold class.
        positives = y.sum().item()
        negatives = len(y) - positives

        if positives == 0 or negatives == 0:
            raise ValueError("Training requires both classes.")

        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / positives]))

        optimizer = torch.optim.Adam(
            self.model_.parameters(),
            lr=self.learning_rate,
        )

        generator = torch.Generator().manual_seed(self.seed)

        loader = DataLoader(
            TensorDataset(X, y),
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        self.model_.train()

        for _ in range(self.epochs):
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                logits = self.model_(X_batch)
                loss = loss_fn(logits, y_batch)
                loss.backward()
                optimizer.step()

        return self

    # Return probabilities for both classes.
    def predict_proba(self, X):
        self.model_.eval()

        X = torch.tensor(np.asarray(X), dtype=torch.float32)

        with torch.no_grad():
            probabilities = torch.sigmoid(self.model_(X)).numpy().ravel()

        return np.column_stack((1 - probabilities, probabilities))

    # Convert probabilities into binary predictions.
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# Build candidate models using configuration settings.
def build_models(cfg):
    settings = cfg["model"]
    seed = cfg["seed"]
    models = {}

    logistic = settings["logistic_regression"]

    for c in logistic["C"]:
        models[f"logistic_C_{c}"] = Pipeline(
            [
                ("imputer", build_imputer(cfg)),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=c,
                        max_iter=logistic["max_iter"],
                        class_weight=logistic["class_weight"],
                        random_state=seed,
                    ),
                ),
            ]
        )

    forest = settings["random_forest"]

    for depth in forest["max_depth"]:
        models[f"forest_depth_{depth}"] = Pipeline(
            [
                ("imputer", build_imputer(cfg)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=forest["n_estimators"],
                        max_depth=depth,
                        class_weight=forest["class_weight"],
                        random_state=seed,
                    ),
                ),
            ]
        )

    neural = settings["pytorch"]

    models["pytorch"] = Pipeline(
        [
            ("imputer", build_imputer(cfg)),
            ("scaler", StandardScaler()),
            (
                "model",
                TorchClassifier(
                    hidden_sizes=tuple(neural["hidden_sizes"]),
                    learning_rate=neural["learning_rate"],
                    epochs=neural["epochs"],
                    batch_size=neural["batch_size"],
                    seed=seed,
                ),
            ),
        ]
    )

    return models
