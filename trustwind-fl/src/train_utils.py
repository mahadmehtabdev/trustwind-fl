from __future__ import annotations

import copy
import numpy as np
import torch
torch.set_num_threads(1)
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(X, y, batch_size: int = 64, shuffle: bool = True):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_model(model, X, y, epochs: int = 3, lr: float = 0.01, batch_size: int = 64):
    model.train()
    loader = make_loader(X, y, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    return model


def predict(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        prob = torch.softmax(logits, dim=1)[:, 1].numpy()
    pred = (prob >= 0.5).astype(int)
    return pred, prob


def evaluate(model, X, y):
    pred, prob = predict(model, X)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def get_weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def set_weights(model, weights):
    model.load_state_dict(copy.deepcopy(weights))
    return model


def average_weights(weight_list, data_sizes, dp_noise_std: float = 0.0, seed: int = 42):
    total = float(sum(data_sizes))
    avg = {}
    rng = torch.Generator().manual_seed(seed)
    for key in weight_list[0].keys():
        stacked = sum((data_sizes[i] / total) * weight_list[i][key] for i in range(len(weight_list)))
        if dp_noise_std > 0:
            noise = torch.normal(mean=0.0, std=dp_noise_std, size=stacked.shape, generator=rng)
            stacked = stacked + noise
        avg[key] = stacked
    return avg
