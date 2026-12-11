# Medical Insurance Cost Prediction — End-to-End ML Pipeline

Predicts annual medical insurance charges from a person's age, sex, BMI, number of children, smoking status and region, using a **Scikit-learn `Pipeline` + `ColumnTransformer`** that takes raw data in and returns a prediction out.

**Tech stack:** Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Jupyter

## Results

| Model | CV R² (5-fold) | Test R² | MAE | RMSE |
|---|---|---|---|---|
| Baseline Linear Regression (raw features) | 0.723 | 0.807 | 4,177 | 5,956 |
| **Linear Regression + feature engineering** | **0.844** | **0.906** | **2,387** | **4,156** |
| Linear Regression + log-transformed target | 0.385 | 0.675 | 3,856 | 7,725 |

Feature engineering raised test R² from **0.81 to 0.91** and cut mean absolute error by about **43%**. The log-target variant was tested and rejected because it performed worse on this data.

![Model comparison](reports/figures/model_comparison.png)

## Workflow

1. **Data validation:** checked data types, missing values and duplicates (1 duplicate row removed, 1,337 rows kept).
2. **EDA:** charges are right-skewed; smoking is the strongest driver; smokers with BMI ≥ 30 form a distinct high-cost group.
3. **Feature engineering:**
   - `bmi_category` — ordinal: underweight < normal < overweight < obese
   - `smoker_obese` — binary interaction: smoker AND BMI ≥ 30
4. **Preprocessing with `ColumnTransformer`:**

   | Feature type | Columns | Transformer |
   |---|---|---|
   | Numerical | age, bmi, children | `StandardScaler` |
   | Binary | sex, smoker, smoker_obese | `OneHotEncoder(drop="if_binary")` |
   | Nominal | region | `OneHotEncoder` |
   | Ordinal | bmi_category | `OrdinalEncoder` |

5. **Modeling:** 80:20 train-test split, 5-fold cross-validation on the training set, Linear Regression.
6. **Evaluation:** R², MAE, RMSE and residual analysis.

Feature engineering runs inside the pipeline (`FunctionTransformer`), so the saved model accepts raw input and there is no train/serve mismatch.

## Residual analysis

![Residual analysis](reports/figures/residual_analysis.png)

Most residuals are centred on zero. A small cluster of large positive residuals remains, meaning some people have higher charges than the available features explain (likely due to medical history that is not in the dataset).

![Coefficients](reports/figures/coefficients.png)

## Project structure

```
├── data/insurance.csv                       # dataset (1,338 rows)
├── notebooks/insurance_cost_prediction.ipynb # EDA + step-by-step walkthrough
├── src/
│   ├── features.py    # feature engineering, ColumnTransformer, pipelines
│   ├── train.py       # trains, compares and evaluates models; saves best model
│   └── predict.py     # command-line prediction with the saved model
├── models/insurance_model.joblib
├── reports/metrics.json
├── reports/figures/
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py --age 35 --sex male --bmi 31.2 --children 2 --smoker yes --region southeast
# Predicted annual insurance charges: $40,207.77
```

## Dataset

Medical Cost Personal Dataset (1,338 records), from *Machine Learning with R* by Brett Lantz, via [stedy/Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets).

## Author

**Koyyana Tarun Kumar** · [GitHub](https://github.com/tarun-koyyana) · [LinkedIn](https://www.linkedin.com/in/tarunkumar-koyyana-306b73297/)
