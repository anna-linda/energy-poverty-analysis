# Energy Poverty Analysis

Statistical analysis of energy poverty trends across European countries, using Eurostat data.

## Overview

This project explores how energy poverty relates to:
- Energy prices (electricity and gas)
- Income inequality (Gini coefficient)
- Share of renewable energy
- Differences between European countries and trends over time

The analysis includes:
- Descriptive statistics and visualizations
- Hypothesis testing (t‑tests, correlations)
- Clustering (K-Means, Gaussian Mixture Models)
- Classification (Gaussian Naive Bayes)

## Repository structure

.
├── src/
│   └── energy_poverty_analysis.py
├── results/
│   └── *.png              # Generated plots and figures
├── requirements.txt
└── README.md

## License

The code in this repository is licensed under the MIT License.  
See the `LICENSE` file for details.

## Data Sources

This repository does **not** include any data files.


All datasets are from **Eurostat** (European Commission Statistics Database).

| File                         | Eurostat dataset (code)                            |
|------------------------------|----------------------------------------------------|
| `electricity_prices.csv`     | Electricity prices by type of user (nrg_pc_204)    |
| `gas_prices.csv`             | Gas prices by type of user (nrg_pc_202)            |
| `population_warm.csv`        | Population unable to keep home adequately warm (ilc_mdes01)|
| `income_distribution.csv`    | Income distribution – Gini coefficient             |
| `share_renewable_energy.csv` | Share of renewable energy in gross final energy consumption (Eurostat energy indicators database) (sdg_07_40)|

Data period: 2003–2024 (varies by dataset).

All datasets are provided by Eurostat (European Commission).
Source: Eurostat, datasets accessed via the Eurostat database, reused in accordance with Eurostat’s copyright and free re-use policy (acknowledgement of source and indication of any changes required).

