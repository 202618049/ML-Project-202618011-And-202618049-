# FreshRetailNet — End-to-End FMCG Demand Forecasting & Inventory Optimization

## Authors : Diya Tilwani & Twinkle Chauhan
## StudentIDs : 202618011 & 202618049

An end-to-end Machine Learning demand forecasting and dynamic inventory replenishment system built on **4.5 million daily store–SKU records** from **FreshRetailNet-50K**. The winning **LightGBM** model is exported to **ONNX** (`demand_model.onnx`) and executed **100% client-side in the browser** via ONNX Runtime Web with zero backend server requirements.

- **Live Web Application:** [https://freshretailnet-demand-forecasting.vercel.app](https://freshretailnet-demand-forecasting.vercel.app)
- **Dataset Link:** [FreshRetailNet-50K](https://share.google/2rJLsjpAsgnzYVzNd) 
- **ML Pipeline Notebook:** [FreshRetailNet_50K_ML_Forecasting.ipynb](./FreshRetailNet_50K_ML_Forecasting.ipynb)

---

## Notebook Pipeline Walkthrough (FreshRetailNet_50K_ML_Forecasting.ipynb)

The notebook implements a structured **4-Phase, 12-Step** production ML workflow with strict temporal causality (zero data leakage).

### Phase 1 — Data Understanding & Preparation

#### Step 1: Dataset Loading & Structural Inspection
- Loaded directly from Hugging Face Parquet storage (`Dingdong-Inc/FreshRetailNet-50K/data/train.parquet`).
- **Raw Dataset Shape:** `4,500,000` rows × `19` columns.
- **Panel Coverage:** `18` cities, `898` stores, `865` products across `90` days (`2024-03-28` to `2024-06-25`), with `0` primary-key `(store_id, product_id, dt)` duplicates.
- Verified 24-hour sequence columns (`hours_sale`, `hours_stock_status`), each containing `24`-element `ndarray` entries.

#### Step 2: Data Quality Assessment
- **Missing Values:** `0` NaN values across all 19 columns.
- **Chronological Continuity:** `90` expected days, `90` actual days (`0` missing dates).
- **Duplicate Checks:** `0` exact scalar duplicates and `0` primary key duplicates.
- **Range & Anomaly Audit:**
  - `sale_amount < 0`: `0`
  - `stock_hour6_22_cnt` outside `[0, 16]`: `0`
  - `precpt < 0`: `0`
  - `discount == 0`: `16,039` anomalous rows
  - `discount < 0 or > 1`: `34` anomalous rows

#### Step 3: Data Cleaning & Record Selection
- Removed invalid records (`discount` outside `(0, 1]`, etc.), dropping `16,073` rows (`4,483,927` remaining).
- Filtered `(store_id, product_id)` pairs with `< 30` unique days of history, dropping `372` rows.
- Dropped heavy 24-hour sequence arrays (`hours_sale`, `hours_stock_status`) and downcasted integer/float dtypes for memory efficiency.
- **Post-Cleaning Dataset:** `4,483,555` rows × `17` columns | `18` cities, `898` stores, `863` products, `49,819` unique `(store_id, product_id)` pairs | **RAM:** `192.4 MB` | `0` NaNs.

#### Step 4: Exploratory Data Analysis (EDA) & Visualization
- **Descriptive Statistics:**
  - `sale_amount`: Mean `0.950`, Std `1.034`, Median `0.700`, Max `27.50`
  - `stock_hour6_22_cnt`: Mean `3.172`, Std `4.594`
  - `discount`: Mean `0.914` | `avg_temperature`: `22.275°C` | `avg_humidity`: `74.442%` | `precpt`: `3.694` | `avg_wind_level`: `1.724`
- **Target Distribution:** `4.47%` zero-sales rows with right-skewness `3.88`.
- **Key Insights:**
  - Holiday lift: Avg sales `1.108` (`holiday_flag=1`) vs `0.868` (`holiday_flag=0`).
  - Promo activity lift: Avg sales `1.013` (`activity_flag=1`) vs `0.912` (`activity_flag=0`).
  - Generated histograms, daily sales trend plots, day-of-week seasonality bars, top-10 cities chart, and a correlation heatmap.

#### Step 5: Time-Series Preparation & Feature Engineering
Sorted chronologically by `['store_id', 'product_id', 'dt']` and engineered **26 strictly causal features**:
- **Calendar & Cyclical:** `day_of_week`, `is_weekend`, `month`, `week_of_year`
- **Lagged Sales:** `lag_1`, `lag_7`, `lag_14`
- **Rolling Window Statistics (shifted by `1` day to prevent leakage):** `rolling_mean_7`, `rolling_std_7`, `rolling_mean_14`
- **Censored Demand & Promo Lags:** `stockout_lag_1`, `discount_lag_1`
- **Categorical Encoding:** `OrdinalEncoder` applied to `city_id`, `store_id`, `management_group_id`, `first_category_id`, `second_category_id`, `third_category_id`, `product_id`
- **Model-Ready Dataset:** Dropped initial 14-day warm-up window → **`3,786,089` rows × `29` columns** (`2024-04-11` to `2024-06-25`).

---

### Phase 2 — Modelling & Prediction

#### Step 6: Chronological Train / Validation / Test Split
Strictly time-ordered split with zero random shuffling and verified zero temporal overlap (`76` total days):

| Split | Date Range | Rows | Share |
| :--- | :--- | :---: | :---: |
| **Train** | `2024-04-11` to `2024-05-26` | `2,291,537` | `60.5%` |
| **Validation** | `2024-05-27` to `2024-06-10` (15 days) | `747,272` | `19.7%` |
| **Test (Holdout)** | `2024-06-11` to `2024-06-25` (15 days) | `747,280` | `19.7%` |

#### Step 7: Baseline Forecasting (Validation Set)
- `Baseline: Historical Mean` — MAE: `0.4053` | RMSE: `0.6514` | WAPE: `41.72%`
- `Baseline: Naive (t-1)` — MAE: `0.4237` | RMSE: `0.6947` | WAPE: `43.62%`
- `Baseline: Seasonal Naive (t-7)` — MAE: `0.4320` | RMSE: `0.6990` | WAPE: `44.47%`

#### Step 8: Machine Learning Model Development (Validation Set)
Trained Decision Tree, Random Forest, Gradient Boosting (`100k`-row sample for sklearn speed), and **LightGBM** (all `2,291,537` training rows):

| Model | MAE | RMSE | WAPE (%) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| **ML: LightGBM** | **0.3184** | **0.5022** | **32.78%** | 88.14 |
| ML: Gradient Boosting | 0.3258 | 0.5121 | 33.53% | 70.23 |
| ML: Random Forest | 0.3312 | 0.5245 | 34.09% | 88.20 |
| ML: Decision Tree | 0.3503 | 0.6035 | 36.06% | 1.52 |

#### Step 9: Hyperparameter Tuning & Target Transformation
- **Top Features (LightGBM Split Importance):** `discount` (`840`), `day_of_week` (`776`), `product_id` (`676`), `lag_1` (`531`), `week_of_year` (`487`), `rolling_std_7` (`481`), `discount_lag_1` (`447`), `rolling_mean_14` (`443`), `third_category_id` (`431`), `avg_temperature` (`423`).
- **Time-Aware Tuning:** `PredefinedSplit` + `RandomizedSearchCV` (8 candidates, optimizing `neg_mean_absolute_error`).
- **Best Hyperparameters:** `n_estimators=600`, `learning_rate=0.03`, `num_leaves=31`, `min_child_samples=100`, `subsample=0.7`, `colsample_bytree=0.7`.
- **Raw vs. `log1p(sale_amount)` Target (Validation):**
  - `Tuned LightGBM (log1p)`: MAE `0.3158` | RMSE `0.4971` | WAPE `32.50%`
  - `Tuned LightGBM (Raw)`: MAE `0.3179` | RMSE `0.4971` | WAPE `32.72%`

#### Step 10: Final Model Evaluation & SHAP Explainability (Untouched 15-Day Test Set)

| Model | MAE | RMSE | WAPE (%) |
| :--- | :---: | :---: | :---: |
| **ML: LightGBM (Winner)** | **0.3457** | **0.5575** | **33.09%** |
| Tuned LightGBM (log1p) | 0.3482 | 0.5692 | 33.32% |
| ML: Gradient Boosting | 0.3548 | 0.5764 | 33.96% |
| ML: Random Forest | 0.3612 | 0.5896 | 34.57% |
| ML: Decision Tree | 0.3797 | 0.6682 | 36.34% |
| Baseline: Seasonal Naive (t-7) | 0.4614 | 0.7478 | 44.17% |
| Baseline: Naive (t-1) | 0.4631 | 0.7539 | 44.32% |
| Baseline: Historical Mean | 0.4678 | 0.7781 | 44.78% |

- **Bias Analysis:** Mean residual `+0.0833` units (`45.4%` overpredicted, `54.5%` underpredicted).
- **Error by Stockout Status:**
  - `In-Stock Day (0 hrs)` (`425,212` rows): MAE `0.3309` | RMSE `0.5453` | WAPE `31.86%`
  - `Stockout Day (>0 hrs)` (`322,068` rows): MAE `0.3709` | RMSE `0.5993` | WAPE `35.23%`
- **Explainability:** Generated `shap.TreeExplainer` summary plot on a `5,000`-row test sample and Actual vs. Predicted daily trajectory & residual distribution plots.

---

### Phase 3 — Business Application

#### Step 11: Dynamic Inventory Optimization
Mapped ML demand forecasts into dynamic **Safety Stock** ($z \cdot \sigma_{\text{error}} \cdot \sqrt{L}$) and **Reorder Point** ($\hat{y} \cdot L + SS$) policies with `L = 3` days lead time, `95%` service level (`z = 1.645`), `$0.50/unit/day` holding cost, and `$2.00/unit` stockout penalty:

| Policy | Avg Inventory (units/day) | Fill Rate (%) | Stockout Days | Holding Cost ($) | Stockout Cost ($) | Total Cost ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ML-Driven Dynamic Policy (LightGBM)** | **3.20** | **100.00%** | **3** | 1,196,495.07 | **2.43** | **1,196,497.50** |
| Static Historical-Average Policy | 3.21 | 99.84% | 2,066 | 1,200,173.50 | 2,449.56 | 1,202,623.13 |

- **Impact:** **99.85% reduction in stockout days** (`2,066` → `3`), **100% fill rate**, and **$6,125.63 lower total cost** on the 15-day holdout.

---

### Phase 4 — Deployment

#### Step 12: ONNX Export & Verification
- Converted the winning `ML: LightGBM` model (`[None, 26]` `float32` input, ONNX opset `12`) to `./public/demand_model.onnx` (`685 KB`) and exported feature order, training medians, and holdout benchmarks to `./public/model_meta.json` (`2.27 KB`).
- **ONNX vs. Native LightGBM Parity Check (5 Test Rows):** Max absolute difference = `3.43e-06`.

---

## Live Web Dashboard (`index.html`)

The deployed dashboard runs ONNX inference directly in the browser and provides **9 interactive modules**:

1. **Overview & Simulator:** Live AI Inventory Decision Assistant banner, KPI cards, 4 scenario presets (`Normal`, `Promo`, `Rainy`, `Holiday`), 7 feature sliders, Weekend/Holiday/Promo toggles, 7-day rolling forecast vs. ROP chart, and scenario sensitivity chart.
2. **Model Benchmarks:** Holdout Test WAPE comparison bar chart and MAE/RMSE/WAPE table.
3. **Forecast Schedule:** 7-day interactive replenishment planner with per-day promo toggles, delivery restock overrides, and stock burn-down chart.
4. **Explainable AI (XAI):** Real-time local feature perturbation swing analysis (`low → high` ONNX sensitivity).
5. **Inventory Intelligence:** Live stockout probability, suggested order quantity, stock status, and daily holding simulator.
6. **Forecast Uncertainty:** 7-day `P10 / P50 / P90` prediction interval band.
7. **Model Monitoring:** Drift alert threshold tracker (`WAPE`, `MAE`, `RMSE`) and stability chart.
8. **Business Intelligence:** Live unit economics simulator (`7d Revenue`, `7d Profit`, `Stockout Loss`, `Annual Turns`).
9. **Reports & Exports:** Zero-backend CSV download, clipboard copy, and print/PDF export.

---

## Repository Structure

```text
Freshretailnet-Demand-Forecasting/
├── FreshRetailNet_50K_ML_Forecasting.ipynb   # Full 12-step ML & ONNX pipeline
├── index.html                                # Client-side ONNX Web dashboard
├── vercel.json                               # Vercel deployment config
├── README.md                                 # Project documentation
├──.gitignore
├── public/
│   ├── demand_model.onnx                     # Exported LightGBM ONNX model
│   └── model_meta.json                       # Feature schema, medians & metrics
└── spark-admin-v1.0.0/
    └── assets/css/main.css                   # Dashboard theme stylesheet
```

