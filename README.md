# Next-Basket Grocery Reorder Prediction (Instacart)

Predicting which previously purchased grocery items a customer will add to their next order using historical transaction data from the Instacart Market Basket dataset.

## Problem Overview

Every time a customer places a grocery order, a large share of the basket consists of repeat staples—but most items they have ever tried in the past will *not* appear in any single upcoming order (~90/10 class imbalance).

To model this cleanly without data leakage:
- **Features (`X`)** are built strictly from past orders (`order_products__prior`).
- **Labels (`y`)** come strictly from each customer's next basket (`order_products__train`).
- **Validation** uses 5-fold `GroupKFold` grouped by `user_id` so the same customer never appears in both training and validation.

## Dataset

Source: [Instacart Online Grocery Basket Analysis Dataset (Kaggle)](https://www.kaggle.com/datasets/yasserh/instacart-online-grocery-basket-analysis-dataset)

Raw CSV files are not included in this repository. To run the notebook locally or on Kaggle, download the 6 tables (`orders.csv`, `products.csv`, `aisles.csv`, `departments.csv`, `order_products__prior.csv`, and `order_products__train.csv`) and update the input paths in Section 1.

Because `order_products__prior` contains 32.4M+ rows (3.6+ GB in memory after joins), this pipeline samples **30,000 labeled `user_id`s** from `order_products__train` and filters both tables to those customers before feature engineering.

## Workflow Summary

1. **Data Audit & EDA (`ord_pri`)**
   - Verified zero duplicate rows across both merged tables.
   - Confirmed `days_since_prior_order` nulls (6.41%) occur strictly on a customer's first order (`order_number == 1`), while `0.0` reflects real same-day repeat orders—so nulls were left intact rather than filled with `0`.
   - Analyzed order volume by department/aisle (`produce` and `dairy eggs` lead), product volume vs. reorder rate (`Banana` leads volume; specialty milk items lead reorder rate at 84–86%), and hourly shopping trends (peak activity between 9 AM and 4 PM).
2. **Feature Engineering (`df_model`)**
   - Rolled prior history up to one row per `(user_id, product_id)` pair with **24 numeric features** across four groups:
     - **User-level (6):** total orders, avg days between orders (computed at the order level to avoid basket-size bias), avg basket size, total items, distinct products, overall reorder rate.
     - **Product-level (4):** total purchases, unique buyers, product reorder rate, avg cart position.
     - **User–Product interaction (8):** times bought, first/last order number, avg cart position, overall order rate, orders since last purchase (recency), order rate since first trying the item, cart position vs. product average.
     - **Aisle & Department affinity (6):** purchase counts, share of user's total items, and reorder rates in that aisle and department.
3. **Modeling & Threshold Tuning**
   - Benchmarked **Logistic Regression** (with `StandardScaler` fit inside each training fold), **LightGBM**, and **XGBoost** (`tree_method="hist"`) across the exact same 5 `GroupKFold` splits.
   - Swept probability cutoffs below the default `0.50` to maximize out-of-fold F1-score on imbalanced classes.
4. **Explainability**
   - Ran **SHAP (`TreeExplainer`)** on 5,000 unseen validation rows from Fold 5 to inspect which features drive reorder probabilities.

## Results (5-Fold `GroupKFold` Out-of-Fold)

| Model | ROC-AUC | F1 @ 0.50 | Best Threshold | Best F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | 0.8303 | 0.2709 | 0.22 | **0.4363** | 0.3908 | 0.4937 |
| **XGBoost** | **0.8304** | 0.2710 | 0.22 | 0.4361 | 0.3902 | 0.4942 |
| **Logistic Regression** | 0.8236 | 0.2430 | 0.20 | 0.4241 | 0.3710 | 0.4948 |

### Top Reorder Drivers (SHAP)
![SHAP Summary](shap_summary.png)
- **`up_orders_since_last` (strongest driver):** Lower values (items bought in the customer's most recent orders) strongly increase predicted reorder probability, while items untouched for many orders push predictions sharply down.
- **`up_order_rate` & `up_order_rate_since_first`:** Higher repeat rates across a shopper's history—especially since they first tried the product—consistently push predictions upward.
- **`up_times_bought` & `prod_reorder_rate`:** Frequently repurchased items and products with naturally high platform-wide repeat loyalty (like milk and fresh produce staples) reinforce higher reorder scores.

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `LightGBM` · `XGBoost` · `SHAP` · `Matplotlib` · `Seaborn`

## Future Improvements

- Scale from 30,000 users to all ~131,000 labeled users using Polars or PySpark.
- Compute global product-level aggregates strictly inside each cross-validation fold.
- Track mean per-order F1 alongside overall binary F1 to mirror real basket-level evaluation.
