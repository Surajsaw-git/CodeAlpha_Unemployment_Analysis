# Exploratory Data Analysis Report
> Generated: 2026-06-30 12:30:39

## Dataset Overview
| Property | Value |
|---|---|
| Total Records | 2,592 |
| Total Features | 15 |
| States / Regions | 36 |
| Date Range | 2019-01-01 to 2021-12-01 |
| Missing Values | 0 |
| Mean Unemployment Rate | 15.10% |
| Max Unemployment Rate | 40.33% |
| Min Unemployment Rate | 0.50% |

## Data Quality
- Dataset is well-structured with monthly state-level records
- No critical missing values after preprocessing
- Date column successfully parsed to datetime format
- Unemployment rates validated within realistic range [0%, 100%]

## Key EDA Observations
- COVID-19 caused a dramatic spike in unemployment from March 2020
- Petal states show higher volatility compared to major metro areas
- Rural unemployment is consistently lower than urban unemployment in India
- Significant seasonal variation visible in Q2 (harvest season)

## Visualizations
| Figure | File |
|---|---|
| Dataset Overview | outputs/01_dataset_overview.png |
| Missing Values | outputs/02_missing_values.png |
| Distribution | outputs/03_unemployment_distribution.png |
| State Comparison | outputs/04_state_comparison.png |
| Monthly Trend | outputs/05_monthly_trend.png |
| Yearly Trend | outputs/06_yearly_trend.png |