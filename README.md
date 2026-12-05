# Regret-Bounded Adaptive Hybrid Probabilistic Forecasting for VRES Grid Stability

Official reproducible codebase for the manuscript *"Adaptive Hybrid Probabilistic Machine Learning for Stress-Testing Power Grid Stability under Extreme VRES Fluctuations in Digital Twins"*.

## Dataset & Archive
Empirical telemetry from the Belgian Transmission System Operator (**Elia Group Open Data Portal**, 2023, 15-minute resolution, $N = 35,040$ steps) is packaged in `ods032.zip` (containing `ods031.csv` for wind power and `ods032.csv` for solar photovoltaic power).

## Reproducing Paper Results (Tables 2–3 and Fig. 5b)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the multi-seed experimental pipeline (automatically extracts `ods032.zip` and runs 5 independent random seeds: `42, 102, 202, 302, 402` with strict 70%/15%/15% chronological splitting):
   ```bash
   python main.py
   ```
