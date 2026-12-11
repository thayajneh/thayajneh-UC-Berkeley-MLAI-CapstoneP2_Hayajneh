# Phishing URL Detection Using Machine Learning

**Thaier Hayajneh, Ph.D. | UC Berkeley Machine Learning & AI Professional Certificate | Capstone, Part 2**

## Overview

This applied cybersecurity project compares machine learning classifiers for detecting phishing URLs using a dataset described in the original report as containing 11,055 entries and 32 columns.

## Approach

- Exploratory analysis, preprocessing and feature engineering.
- Comparative evaluation of random forests, gradient boosting, logistic regression, decision trees, k-nearest neighbors, support vector machines and Gaussian naive Bayes.
- Exploration of a feed-forward neural network.
- Feature importance analysis and discussion of practical detection requirements.

## Evaluation

The original project report records accuracy, AUC, F1-score, precision and recall. These are exploratory results from the course project, not independently reproduced or validated deployment metrics. The report's metric definitions, evaluation splits and consistency should be checked before citing numerical results or comparing models.

## Project files

- [Model development notebook](Capstone_Part_2.ipynb)
- [Full capstone report (PDF)](Capstone%20Report.pdf)
- [Original report summary](Capstone_Report_Summary.md)
- [Part 1 — exploratory data analysis](https://github.com/thayajneh/UC-Berkeley-MLAI-CapstoneP1_Hayajneh)

## Reproducing the analysis

Use a Python/Jupyter environment with the packages imported in the notebook, obtain the dataset referenced in the original report and update environment-specific paths. Review the original notebook before running the complete experiment.

## Future research

Independent temporal and external-dataset evaluation, leakage-resistant validation, robustness to evolving phishing tactics, and assessment of false positives are important next steps. This repository documents an educational experiment, not a production-ready security system.

---
[UC Berkeley professional certificate portfolio](https://github.com/thayajneh/thayajneh/tree/main/portfolio/uc-berkeley-mlai) · [Academic and research profile](https://github.com/thayajneh)
