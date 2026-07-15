from __future__ import annotations

from src.model import RiskMLP
from src.train_utils import average_weights, get_weights, set_weights, train_model


def run_fedavg(client_arrays, input_dim: int, rounds: int = 20, local_epochs: int = 3,
               batch_size: int = 64, lr: float = 0.01, hidden_dim: int = 32,
               dp_noise_std: float = 0.0, seed: int = 42):
    global_model = RiskMLP(input_dim=input_dim, hidden_dim=hidden_dim)
    data_sizes = [len(y) for _, y in client_arrays]

    for r in range(rounds):
        local_weights = []
        base = get_weights(global_model)
        for X_client, y_client in client_arrays:
            local_model = RiskMLP(input_dim=input_dim, hidden_dim=hidden_dim)
            set_weights(local_model, base)
            train_model(local_model, X_client, y_client, epochs=local_epochs, lr=lr, batch_size=batch_size)
            local_weights.append(get_weights(local_model))
        new_weights = average_weights(local_weights, data_sizes, dp_noise_std=dp_noise_std, seed=seed + r)
        set_weights(global_model, new_weights)
    return global_model
