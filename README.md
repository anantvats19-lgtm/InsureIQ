# InsureIQ — Health Insurance ML Platform

AI-powered health insurance risk assessment and premium estimation platform built using machine learning and Streamlit.

InsureIQ predicts:
- Health risk score
- Claim probability
- Estimated insurance charges
- Risk-adjusted premium pricing

The platform combines predictive analytics, model interpretability, and an interactive dashboard interface to simulate real-world insurance underwriting workflows.

---

# Features

- Multi-model ML pipeline for healthcare insurance analytics
- Real-time health risk assessment
- Claim probability prediction
- Dynamic premium estimation engine
- Interactive Streamlit dashboard
- Risk-tier classification system
- Residual analysis and model evaluation
- Permutation-based feature importance visualization
- Premium loading simulation using custom underwriting logic

---


# Machine Learning Pipeline

The system uses multiple supervised learning models for different insurance prediction tasks:

| Component | Purpose |
|---|---|
| Risk Model | Predicts normalized patient health risk score |
| Claim Model | Estimates insurance claim probability |
| Charges Model | Predicts expected annual insurance charges |

The pipeline includes:
- Data preprocessing
- Feature engineering
- Model training
- Hyperparameter tuning
- Performance evaluation
- Visualization and analytics

---

# Model Performance

| Model | Metric | Score |
|---|---|---|
| Risk Prediction | R² | 0.938 |
| Risk Prediction | RMSE | 0.0459 |
| Claim Prediction | ROC-AUC | 0.981 |
| Claim Prediction | Accuracy | 90.0%+ |
| Charges Prediction | R² | 0.841 |
| Charges Prediction | RMSE | ₹4,965 |

---

# Premium Pricing Logic

The premium estimation system applies risk-adjusted loading based on predicted health risk.

```python
Adjusted Premium = Predicted Charges × (1 + α × Risk Score)