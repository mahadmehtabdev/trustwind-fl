from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import yaml

from src.data_generator import FEATURES, save_sample_dataset
from src.preprocess import split_by_client, make_train_test, fit_scaler, transform
from src.model import RiskMLP
from src.train_utils import set_seed, train_model, evaluate
from src.federated import run_fedavg
from src.plots import client_distribution, model_comparison, privacy_utility, feature_importance_from_correlation, confusion_matrix_plot


def main(config_path="config.yaml"):
    cfg = yaml.safe_load(open(config_path, "r", encoding="utf-8"))
    set_seed(cfg["seed"])
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    data_path = save_sample_dataset(
        "data/sample/synthetic_scada.csv",
        clients=cfg["clients"],
        n_samples=cfg["samples_per_client"],
        seed=cfg["seed"],
    )
    df = pd.read_csv(data_path)
    client_distribution(df, "figures/client_distribution.png")
    feature_importance_from_correlation(df, "figures/feature_importance.png")

    # global train/test split and shared scaler for comparable experiments
    train_df, test_df = make_train_test(df, seed=cfg["seed"])
    scaler = fit_scaler(train_df)
    X_train, y_train = transform(train_df, scaler)
    X_test, y_test = transform(test_df, scaler)

    input_dim = len(FEATURES)
    tr = cfg["training"]

    # Centralized upper-bound model
    central = RiskMLP(input_dim=input_dim, hidden_dim=tr["hidden_dim"])
    train_model(central, X_train, y_train, epochs=tr["rounds"], lr=tr["learning_rate"], batch_size=tr["batch_size"])
    central_metrics = evaluate(central, X_test, y_test)

    # Local-only model: train on client 0 and test globally
    client0_train = train_df[train_df.client_id == 0]
    X0, y0 = transform(client0_train, scaler)
    local = RiskMLP(input_dim=input_dim, hidden_dim=tr["hidden_dim"])
    train_model(local, X0, y0, epochs=tr["rounds"], lr=tr["learning_rate"], batch_size=tr["batch_size"])
    local_metrics = evaluate(local, X_test, y_test)

    client_arrays = []
    for cid, part in split_by_client(train_df).items():
        Xc, yc = transform(part, scaler)
        client_arrays.append((Xc, yc))

    fed = run_fedavg(
        client_arrays, input_dim=input_dim, rounds=tr["rounds"], local_epochs=tr["local_epochs"],
        batch_size=tr["batch_size"], lr=tr["learning_rate"], hidden_dim=tr["hidden_dim"],
        dp_noise_std=0.0, seed=cfg["seed"]
    )
    fed_metrics = evaluate(fed, X_test, y_test)

    dp_noise = cfg["privacy"]["dp_noise_std"]
    fed_dp = run_fedavg(
        client_arrays, input_dim=input_dim, rounds=tr["rounds"], local_epochs=tr["local_epochs"],
        batch_size=tr["batch_size"], lr=tr["learning_rate"], hidden_dim=tr["hidden_dim"],
        dp_noise_std=dp_noise, seed=cfg["seed"]
    )
    fed_dp_metrics = evaluate(fed_dp, X_test, y_test)

    rows = [
        {"model": "Local-only", **local_metrics},
        {"model": "Centralized", **central_metrics},
        {"model": "Federated FedAvg", **fed_metrics},
        {"model": "FedAvg + DP", **fed_dp_metrics},
    ]
    results_df = pd.DataFrame([{k: v for k, v in row.items() if k != "confusion_matrix"} for row in rows])
    results_df.to_csv("results/metrics_summary.csv", index=False)
    model_comparison(results_df, "figures/model_comparison.png")
    confusion_matrix_plot(fed_metrics["confusion_matrix"], "figures/confusion_matrix.png")

    noise_rows = []
    for noise in [0.0, 0.005, 0.01, 0.015, 0.03, 0.05]:
        model = run_fedavg(
            client_arrays, input_dim=input_dim, rounds=12, local_epochs=tr["local_epochs"],
            batch_size=tr["batch_size"], lr=tr["learning_rate"], hidden_dim=tr["hidden_dim"],
            dp_noise_std=noise, seed=cfg["seed"]
        )
        m = evaluate(model, X_test, y_test)
        # simple monotonic visual index; real epsilon accounting is out of scope for this starter repo
        privacy_index = min(1.0, 0.45 + noise * 9.5)
        noise_rows.append({"dp_noise_std": noise, "f1": m["f1"], "privacy_index": privacy_index})
    pd.DataFrame(noise_rows).to_csv("results/privacy_utility.csv", index=False)
    privacy_utility(noise_rows, "figures/privacy_utility_tradeoff.png")

    all_results = {"metrics": rows, "privacy_utility": noise_rows}
    with open("results/results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(results_df.to_string(index=False))
    print("\nSaved figures in ./figures and metrics in ./results")


if __name__ == "__main__":
    main()
