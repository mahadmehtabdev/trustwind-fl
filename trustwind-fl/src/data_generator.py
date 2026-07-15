from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Iterable

FEATURES = [
    "wind_speed", "active_power", "rotor_speed", "generator_speed",
    "gearbox_oil_temp", "generator_temp", "bearing_temp",
    "vibration_x", "vibration_y", "ambient_temp", "hydraulic_pressure", "reactive_power",
]


def _client_shift(client_id: int) -> dict[str, float]:
    """Client-specific operating condition shift to simulate non-IID wind farms."""
    shifts = {
        0: {"wind_speed": 0.0, "ambient_temp": 0.0, "load": 0.0, "fault_rate": 0.14},
        1: {"wind_speed": 1.2, "ambient_temp": 3.0, "load": 0.35, "fault_rate": 0.18},
        2: {"wind_speed": -0.7, "ambient_temp": -2.0, "load": -0.2, "fault_rate": 0.12},
    }
    return shifts[client_id]


def make_client_data(client_id: int, n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Create a CARE-style synthetic SCADA dataset for one wind farm client.

    The generator is intentionally transparent: normal operating variables are sampled first,
    then fault risk is produced from high vibration, high temperatures, and power mismatch.
    This lets the federated-learning pipeline run without distributing the original research dataset.
    """
    rng = np.random.default_rng(seed + client_id * 100)
    s = _client_shift(client_id)

    wind_speed = rng.normal(9.5 + s["wind_speed"], 2.0, n_samples).clip(2, 18)
    ambient_temp = rng.normal(12 + s["ambient_temp"], 5.0, n_samples).clip(-5, 35)
    rotor_speed = (wind_speed * 1.25 + rng.normal(0, 1.1, n_samples)).clip(2, 25)
    generator_speed = (rotor_speed * 72 + rng.normal(0, 35, n_samples)).clip(200, 1900)
    active_power = (wind_speed ** 3) * (2.6 + s["load"]) + rng.normal(0, 110, n_samples)
    active_power = active_power.clip(0, 3200)
    reactive_power = active_power * rng.normal(0.08, 0.02, n_samples) + rng.normal(0, 25, n_samples)
    hydraulic_pressure = rng.normal(165 + 2 * s["load"], 7.5, n_samples)

    # latent degradation/fault state
    fault = rng.random(n_samples) < s["fault_rate"]
    warning = (~fault) & (rng.random(n_samples) < 0.12)
    degradation = fault.astype(float) * rng.normal(1.0, 0.18, n_samples) + warning.astype(float) * rng.normal(0.45, 0.10, n_samples)

    gearbox_oil_temp = 48 + ambient_temp * 0.35 + active_power / 240 + degradation * 18 + rng.normal(0, 3.0, n_samples)
    generator_temp = 44 + ambient_temp * 0.28 + active_power / 310 + degradation * 12 + rng.normal(0, 3.2, n_samples)
    bearing_temp = 40 + ambient_temp * 0.20 + rotor_speed * 0.9 + degradation * 14 + rng.normal(0, 2.8, n_samples)
    vibration_x = rng.normal(0.55 + degradation * 1.15, 0.18, n_samples).clip(0, 3)
    vibration_y = rng.normal(0.50 + degradation * 0.95, 0.16, n_samples).clip(0, 3)

    # The label is based on observable abnormal sensor behavior.
    risk_score = (
        0.032 * gearbox_oil_temp
        + 0.030 * bearing_temp
        + 1.75 * vibration_x
        + 1.45 * vibration_y
        - 0.0016 * active_power
        + rng.normal(0, 0.8, n_samples)
    )
    threshold = np.quantile(risk_score, 0.80)
    label = (risk_score > threshold).astype(int)

    df = pd.DataFrame({
        "client_id": client_id,
        "wind_speed": wind_speed,
        "active_power": active_power,
        "rotor_speed": rotor_speed,
        "generator_speed": generator_speed,
        "gearbox_oil_temp": gearbox_oil_temp,
        "generator_temp": generator_temp,
        "bearing_temp": bearing_temp,
        "vibration_x": vibration_x,
        "vibration_y": vibration_y,
        "ambient_temp": ambient_temp,
        "hydraulic_pressure": hydraulic_pressure,
        "reactive_power": reactive_power,
        "fault_label": label,
    })
    return df


def make_federated_dataset(clients: int = 3, n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    frames = [make_client_data(i, n_samples=n_samples, seed=seed) for i in range(clients)]
    return pd.concat(frames, ignore_index=True)


def save_sample_dataset(path: str | Path, clients: int = 3, n_samples: int = 1200, seed: int = 42) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = make_federated_dataset(clients=clients, n_samples=n_samples, seed=seed)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    save_sample_dataset("data/sample/synthetic_scada.csv")
