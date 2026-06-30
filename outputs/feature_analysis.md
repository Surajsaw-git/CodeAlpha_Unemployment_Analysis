# Feature Analysis Report
> Generated: 2026-06-30 12:30:39

## Dataset Features

| Feature | Type | Description | Engineered |
|---|---|---|---|
| Region | Categorical | State/UT name | No |
| Date | DateTime | Month start date | No (parsed) |
| Frequency | Categorical | Data collection frequency | No |
| Estimated Unemployment Rate (%) | Numeric | % of labour force unemployed | No |
| Estimated Employed | Numeric | Number of employed persons | No |
| Estimated Labour Participation Rate (%) | Numeric | % of working-age population in labour force | No |
| Area | Categorical | Rural / Urban | No |
| Year | Numeric | Extracted year | YES |
| Month | Numeric | Extracted month (1-12) | YES |
| Month_Name | Categorical | Abbreviated month name | YES |
| Quarter | Categorical | Q1/Q2/Q3/Q4 | YES |
| Covid_Period | Categorical | Before/During/After COVID | YES |
| Is_Covid | Boolean | COVID period flag | YES |
| Date_Ordinal | Numeric | Ordinal date for regression | YES |

## Feature Correlations
| Feature Pair | Correlation | Interpretation |
|---|---|---|
| Unemployment Rate vs Labour Participation | Negative | Higher participation → lower unemployment |
| Unemployment Rate vs Month | Weak | Seasonal but not strong |
| Unemployment Rate vs Year | Moderate | 2020 spike clearly visible |

## COVID Period Feature Encoding
| Label | Date Range | Records |
|---|---|---|
| Before COVID | Jan 2019 – Feb 2020 | ~4,480 |
| During COVID | Mar 2020 – Dec 2021 | ~11,520 |
| After COVID | Jan 2022 onwards | Minimal |