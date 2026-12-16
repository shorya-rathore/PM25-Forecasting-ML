# Next-Day PM2.5 Forecasting and Spatial Heatmap Generation

A machine learning project developed as part of **CS771: Introduction to Machine Learning — Mini-Project 1** at the Indian Institute of Technology Kanpur.

The project focuses on forecasting next-day PM2.5 concentrations across a network of 468 monitoring stations in Bihar and generating spatial pollution maps using historical air-quality measurements.

## Project Overview

Air pollution forecasting is an important component of environmental monitoring and public health planning. This project develops a data-driven pipeline to predict PM2.5 concentrations using historical sensor measurements and spatial relationships between monitoring stations.

The project was originally assigned as a course problem statement. The `Problem-Statement` directory contains the original assignment package, while the `Solution` directory contains our implementation, trained model, results and final report.

## Objectives

- Clean and analyse raw PM2.5 sensor measurements from Kanpur.
- Develop baseline models for next-day PM2.5 forecasting.
- Engineer temporal, spatial and network-level features.
- Improve forecasting performance using regularised machine learning models.
- Analyse the effect of different forecasting lead times.
- Generate spatial PM2.5 heatmaps and compare predicted pollution patterns with observed measurements.
- Develop a reusable forecasting function for unseen data.

## Methodology

### 1. Data Cleaning and Analysis

Raw Kanpur sensor measurements from July–August 2026 were processed to create an hourly dataset.

The cleaning pipeline identifies:
- Invalid sensor error codes.
- Implausible zero readings.
- Stuck sensor measurements.
- Unreliable sensors.
- Network-wide outages.
- Missing observations.

Sensor calibration relationships and daily PM2.5 patterns were also analysed.

### 2. Baseline Forecasting

The forecasting task predicts PM2.5 concentrations at noon on the following day using information available up to the current day's noon.

Two baselines were evaluated:

- **Persistence Baseline:** Uses the current day's noon measurement as the next-day prediction.
- **Ridge Regression Baseline:** Uses recent hourly observations, neighbouring station measurements and seasonal features.

### 3. Feature Engineering and Model Development

The improved forecasting model uses six groups of features:

1. Base hourly lags and seasonal features.
2. Multi-day historical measurements and rolling statistics.
3. Temporal trends and momentum.
4. Spatial neighbourhood information.
5. Network-wide pollution conditions.
6. Log-transformed features and station-level PCA representations.

A StandardScaler followed by regularised Ridge Regression was used for the final model.

The regularisation parameter was selected as:

`alpha = 1000`

A HistGradientBoostingRegressor was also evaluated for comparison.

An ablation study was conducted to understand the effect of individual feature groups.

### 4. Forecasting Lead-Time Analysis

Forecasting performance was evaluated at five lead times:

- 1 hour
- 3 hours
- 6 hours
- 12 hours
- 24 hours

This analysis examines how prediction accuracy changes with the amount of advance warning.

### 5. Spatial Heatmap Generation

Spatial interpolation was used to convert station-level PM2.5 measurements and predictions into continuous pollution maps.

Inverse Distance Weighting (IDW) was used to generate spatial estimates across the Bihar grid.

Observed, predicted and persistence-based maps were compared to analyse spatial forecasting performance.

### 6. Final Forecasting Model

The final model was refitted using the available January–November 2024 training data.

The trained model and associated preprocessing objects were saved in `model.pkl`.

The `forecast.py` file provides a reusable forecasting function:

`forecast(history, issue_time)`

It returns next-day PM2.5 predictions for all 468 Bihar monitoring stations using historical data available up to the specified issue time.

## Results

The final improved Ridge Regression model achieved the following validation performance on September–November 2024:

| Model | RMSE | MAE |
|---|---:|---:|
| Persistence Baseline | 32.75 | 17.47 |
| Part 1 Ridge Baseline | 29.58 | 18.16 |
| Final Improved Ridge | **28.93** | **17.21** |

All metrics are reported in µg/m³.

The final model achieved approximately a 12% reduction in RMSE compared with the persistence baseline.

The results demonstrate the value of combining historical measurements, spatial neighbourhood information and network-level features for air-quality forecasting.

## Repository Structure

```text
PM25-Forecasting-ML/
│
├── Problem-Statement/
│   ├── data/
│   ├── starter/
│   ├── mini-project-1.pdf
│   ├── README.md
│   └── requirements.txt
│
├── Solution/
│   ├── CS771_Mini_Project_1_Report.pdf
│   ├── solution_notebook.py
│   ├── forecast.py
│   ├── model.pkl
│   ├── bihar_stations.csv
│   ├── kanpur_hourly_clean.csv
│   ├── kanpur_daily_cycle.png
│   ├── lead_time_analysis.png
│   ├── part4_comparison_maps.png
│   └── README.txt
│
├── .gitignore
└── README.md
```

## Technologies Used

- **Programming Language:** Python
- **Data Processing:** NumPy, Pandas
- **Machine Learning:** Scikit-learn
- **Statistical Modelling:** Ridge Regression
- **Dimensionality Reduction:** Principal Component Analysis (PCA)
- **Clustering:** K-Means
- **Visualisation:** Matplotlib
- **Model Persistence:** Joblib

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/shorya-rathore/PM25-Forecasting-ML.git
cd PM25-Forecasting-ML
```

### 2. Install Dependencies

Navigate to the Solution directory:

```bash
cd Solution
```

Install the required Python packages:

```bash
pip install numpy pandas scikit-learn matplotlib scipy joblib
```

Python 3.10 or newer is recommended.

### 3. Run the Solution

Ensure the required assignment datasets are available in a `data/` directory inside `Solution`, or directly alongside the notebook, as expected by the implementation.

Run:

```bash
python solution_notebook.py
```

The notebook implementation executes the project pipeline and generates the analysis figures and trained model.

### 4. Using the Forecasting Function

The final forecasting interface is available in `forecast.py`.

```python
from forecast import forecast

predictions = forecast(history, issue_time)
```

Here:
- `history` is a time-indexed Pandas DataFrame containing historical PM2.5 measurements for the 468 stations.
- `issue_time` is the forecast issue timestamp.

The function returns a Pandas Series containing next-day PM2.5 predictions.

## Documentation and Report

- **Original Assignment:** `Problem-Statement/mini-project-1.pdf`
- **Final Project Report:** `Solution/CS771_Mini_Project_1_Report.pdf`
- **Implementation:** `Solution/solution_notebook.py`
- **Forecasting Interface:** `Solution/forecast.py`

## Contributors

- Akash Gupta
- Jatin Agarwal
- Shantanu Maurya
- Shashwat Tiwari
- Shorya Singh Rathore

**Group:** Loss Functions

**Course:** CS771 — Introduction to Machine Learning

**Institution:** Indian Institute of Technology Kanpur

---

*This repository contains the implementation and documentation of an academic course project developed in response to the CS771 Mini-Project 1 problem statement.*