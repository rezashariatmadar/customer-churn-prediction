# Decisions Log

This document records the major modeling, architectural, and business decisions made throughout the Customer Churn Prediction project.

### Why this dataset was chosen
The IBM Telco Customer Churn dataset was selected because it perfectly encapsulates a classic binary classification problem with a clear and high-impact business story. Its mixed feature types—ranging from numerical billing data to categorical contract terms and service usage patterns—make it an excellent candidate for demonstrating robust preprocessing, class imbalance handling, feature engineering, and model explainability techniques.

### Why certain columns were removed
`customerID` was dropped immediately because it acts as a unique identifier with absolutely no predictive value, representing a risk for data leakage or model overfitting.

### Why specific preprocessing choices were made
We applied median imputation for the minimal missing values in `TotalCharges` to maintain data integrity without introducing significant bias. Categorical variables were one-hot encoded to provide clear numeric signals for our models. Most importantly, we implemented targeted feature engineering—creating `tenure_bucket`, `has_internet`, `service_count`, `contract_risk`, `avg_monthly_charge`, and `charge_ratio`—to capture non-linear behavioral patterns and interaction effects that raw features might obscure. 

### Why certain metrics were prioritized over others
In churn prediction, the business cost of a false negative (failing to identify a churning customer) typically outweighs a false positive (sending a retention offer to a loyal customer). Therefore, **Recall** and the **F1-score** were heavily prioritized over simple Accuracy. We also tracked **ROC-AUC** to measure the model's overall discriminative power across different probability cutoffs.

### Why a particular threshold was selected
Instead of sticking with the default 0.5 probability threshold, we analyzed the precision-recall tradeoff. We selected an optimized lower threshold (0.45) that increases Recall, ensuring the model successfully catches a larger majority of at-risk customers, maximizing the ROI of retention marketing campaigns.

### Why the final architecture was chosen
A robust ensemble approach combining **XGBoost** and a **PyTorch MLP** was chosen as the final architecture. XGBoost inherently handles the tabular nature of the data and provides excellent baseline predictive power, while the PyTorch MLP (structured with 128 -> 64 -> 512 hidden layers, Batch Normalization, and Dropout) identifies deeper, continuous patterns. The ensemble leverages the strengths of both tree-based and neural network paradigms to achieve superior generalization.
