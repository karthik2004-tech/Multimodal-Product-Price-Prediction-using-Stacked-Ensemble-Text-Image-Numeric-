Smart Product Pricing – Machine Learning Project
Overview

This project focuses on building an end-to-end machine learning pipeline to predict product prices using only the information available in the dataset. The goal is to model how product attributes such as description, quantity, units, and packaging influence pricing in an e-commerce setting, without using any external price sources.

The project follows a structured, production-style workflow covering data preprocessing, feature engineering, model training, evaluation, and inference.

Problem Statement

In e-commerce, pricing is influenced by multiple factors including product description, quantity, brand indicators, and packaging. The challenge is to learn these complex relationships from historical data and accurately predict the price for unseen products.

The target variable is product price, and the evaluation metric used is SMAPE (Symmetric Mean Absolute Percentage Error).

Dataset

The dataset contains:

sample_id – Unique identifier

catalog_content – Product title, description, quantity, and unit

image_link – URL of product image

price – Target variable (available only in training data)

The test dataset does not contain prices and is used for final predictions.

Approach
1. Data Preprocessing

Parsed unstructured catalog_content into structured fields such as item name, quantity value, and unit

Normalized inconsistent units (e.g., grams, ounces, counts)

Handled missing values and noisy entries

2. Feature Engineering

Converted product text into numerical features using TF-IDF

Applied Truncated SVD to reduce dimensionality

Engineered numerical features such as normalized quantity, text length, word count, and digit count

3. Modeling

Used LightGBM, a gradient boosting algorithm suitable for large and sparse datasets

Trained models using cross-validation to avoid overfitting

Evaluated performance using SMAPE and regression metrics

4. Inference

Generated predictions for the test dataset

Ensured outputs followed the required submission format
