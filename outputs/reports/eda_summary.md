# EDA Summary Report

Based on the dataset audit and extensive EDA, here are the core findings:

## Key Drivers of Churn
Contract type and tenure strongly drive churn. Customers on month-to-month contracts leave fastest. Short-term customers lack lock-in, making them high flight risks.

## Feature Power (Information Value)
Core internet services predict churn better than phone services. Online Security and Tech Support show high predictive value (IV > 0.6). Customers missing these add-ons churn more often. 

Gender, Phone Service, and Multiple Lines lack predictive power (IV < 0.01). They act as noise and should be dropped during preprocessing.

## Data Leakage & Redundancy
There is no direct future-leakage. However, `TotalCharges` is highly redundant because it is a deterministic product of `tenure` and `MonthlyCharges`. It retains some predictive power, but linear models might struggle with the multicollinearity.
