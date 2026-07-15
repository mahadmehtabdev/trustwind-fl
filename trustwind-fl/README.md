# TrustWind-FL: Federated Predictive Maintenance for Wind Turbines

This repository supports the course project **Federated Learning-Based Predictive Maintenance of Critical Wind Turbine Components Using Multi-Sensor Data**.

The implementation is a small, reproducible simulation of three wind-farm clients. Each client keeps its own SCADA-style sensor data locally. A central server aggregates model updates with Federated Averaging (FedAvg). A differentially private variant adds Gaussian noise to the aggregated model updates to study the privacy-utility trade-off.

## What is included

- Synthetic CARE-style wind turbine SCADA dataset generator
- Local-only, centralized, federated, and FedAvg + DP experiments
- PyTorch MLP classifier for fault-risk prediction
- Federated Averaging implementation
- Evaluation with accuracy, F1-score, recall, precision, and confusion matrix
- Generated figures for the report and presentation

## Project structure

```text
trustwind-fl/
├── config.yaml
├── requirements.txt
├── data/sample/synthetic_scada.csv
├── src/
│   ├── data_generator.py
│   ├── preprocess.py
│   ├── model.py
│   ├── train_utils.py
│   ├── federated.py
│   ├── plots.py
│   └── run_experiment.py
├── figures/
├── results/
└── tests/
```

## How to run

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python -m src.run_experiment
```

After the run, check:

```text
figures/
results/metrics_summary.csv
results/privacy_utility.csv
results/results.json
```

## Notes on the dataset

The repository uses a transparent synthetic SCADA-style dataset so that the full pipeline can be shared publicly on GitHub without licensing or data-access problems. The report discusses the CARE wind-turbine dataset as a realistic reference for multi-farm SCADA heterogeneity. In a later extension, the synthetic generator can be replaced with the original dataset after following its access and citation requirements.

## Experiment settings

The four settings are:

1. **Local-only:** one wind farm trains alone.
2. **Centralized upper bound:** all data is pooled for comparison only.
3. **Federated FedAvg:** clients cooperate without sending raw data.
4. **FedAvg + DP:** Gaussian noise is added to updates to test the privacy-utility trade-off.


## Reproduced simulation result

The included run uses **3 simulated wind-farm clients**, **8 communication rounds**, **2 local epochs**, and a small PyTorch MLP. The generated federated-model results are:

| Setting | Accuracy | F1-score | Recall | Precision |
|---|---:|---:|---:|---:|
| Local-only | 88.46% | 74.17% | 82.35% | 67.47% |
| Centralized upper bound | 91.12% | 78.57% | 80.88% | 76.39% |
| Federated FedAvg | 90.83% | 77.70% | 79.41% | 76.06% |
| FedAvg + DP | 91.72% | 79.71% | 80.88% | 78.57% |

The infographic in `figures/trustwind_fl_infographic.png` uses the **Federated FedAvg** row, because this is the main model setting discussed in the course report.

## Important limitation

This is a course-level simulation, not a certified industrial maintenance system. The code demonstrates the learning pipeline and evaluation logic; real deployment would require validated turbine data, maintenance labels, site-specific safety checks, and expert review.
