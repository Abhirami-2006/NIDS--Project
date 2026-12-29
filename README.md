<div align="center">

# Intelligent Network Intrusion Detection System

**Machine Learning · Network Security · Explainable AI**

A team-based academic project exploring machine-learning approaches to network intrusion detection, with a Random Forest classifier and SHAP-based model explainability.

</div>

---

## Overview

Network Intrusion Detection Systems (NIDS) analyse network activity to identify traffic patterns that may indicate malicious behaviour. This project applies a machine-learning workflow to network-traffic data and explores how explainability techniques can make model outputs easier to interpret.

The project uses a Random Forest classifier and SHAP (SHapley Additive exPlanations) to examine feature importance and the influence of input features on model predictions.

## Key Components

- Data cleaning and preprocessing
- Feature selection and preparation
- Network-traffic classification
- Random Forest model training
- Model evaluation and comparison
- SHAP-based feature-importance analysis and visualisation

## Technology Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Explainable AI | SHAP |
| Visualisation | Matplotlib |
| Development | Jupyter Notebook |

## Workflow

```text
Network-traffic dataset
        |
        v
Data inspection and cleaning
        |
        v
Feature preparation
        |
        v
Training and test split
        |
        v
Random Forest training
        |
        v
Model evaluation
        |
        v
SHAP-based explanation
```

## Model and Explainability

### Random Forest

The project uses a Random Forest classifier to learn patterns from prepared network-traffic features and classify traffic according to the labels available in the dataset.

### SHAP

SHAP is used to explore how input features contribute to model outputs. This supports:

- Global feature-importance analysis
- Understanding the influence of individual features
- Interpreting model behaviour beyond a single accuracy score

## Team Project and Contribution

This repository represents collaborative academic work. The documented work includes data preprocessing, feature preparation, model development and evaluation, and SHAP-based analysis. Individual responsibilities should be described separately when presenting the project in a CV or interview.

## Evaluation

Model performance should be reported using the metrics produced by the actual experiment, such as:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

**Results note:** Numerical results are intentionally not stated here until the final experiment outputs are added. Do not use placeholder or estimated metrics as measured results.

## Potential Improvements

- Add a reproducible dataset and preprocessing description
- Record final evaluation metrics and confusion matrix
- Compare additional baseline classifiers
- Explore real-time traffic ingestion
- Investigate deep-learning approaches
- Package the model behind an API for demonstration

## Project Status

Academic machine-learning project. The repository documents the current model workflow; real-time monitoring and deployment are potential future extensions.

---

<div align="center">

Developed as a collaborative learning project in machine learning and cybersecurity.

</div>
// Deployment Link : https://nids-project-lwr6.onrender.com/
