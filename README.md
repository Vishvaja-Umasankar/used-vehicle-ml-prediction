# Used Vehicle Price Prediction and Sale Classification

**Two supervised-learning tasks on one real-world dataset: predict a used vehicle's selling price (regression), and predict whether it sells within its listing deadline (classification).**

`Python` · `pandas` · `scikit-learn` · `seaborn` · `Jupyter`

## Highlights

- **Regression:** Linear Regression predicts selling price with **R² 0.717**, MAE about $5,085 and RMSE about $7,496 on a held-out test set.
- **Classification:** compared Logistic Regression, Decision Tree and SVM, plus class-balanced versions. The Decision Tree scored best on accuracy (71.3%) and F1 (0.536).
- **Accuracy was misleading.** Only 17% of vehicles missed their deadline, and the first SVM simply predicted "sold on schedule" for everything. I switched to F1 and per-class recall and tested class weighting. Balanced Logistic Regression found **58.3%** of vehicles that missed their deadline, against 28.3% for the Decision Tree.
- **Leakage controlled.** `LISTING_DAYS` is excluded from the price model, and `SELLING_PRICE`, `LISTING_DAYS` and `SALE_DEADLINE` are excluded from the classifier, because they reveal the outcome.

## Data

`used_vehicle_data.csv`: 1,815 vehicles, 18 columns (make, model, year, kilometres, engine size, fuel type, transmission, body type, drivetrain, accidents, owners, warranty, condition score, listing days, selling price).

Data problems found and fixed:

| Issue | Handling |
|---|---|
| 15 duplicate rows | Removed |
| 8 negative values | Removed |
| 4 condition scores outside the valid 1 to 10 range | Set to missing |
| 5 zero engine sizes, 2 impossible years (2027, 2029) | Set to missing, then imputed |
| Inconsistent text (`GASOLINE` vs `gasoline`, `auto` vs `automatic`) | Lowercased, trimmed, standardized |
| Missing values | Median imputation (numeric), most-frequent (categorical), inside the pipeline |

## Method

1. Exploratory analysis: distributions, relationships with price, categorical consistency.
2. Cleaning as above, then separating predictors from the target.
3. **80/20 train/test split** (stratified for classification).
4. A scikit-learn `ColumnTransformer` pipeline (imputation, scaling, one-hot encoding) fitted on training data only, so the test set stays unseen.
5. Model training, evaluation and comparison.

## Results

### Regression: selling price

| Metric | Result |
|---|---:|
| MAE | 5,084.95 |
| RMSE | 7,495.79 |
| R² | 0.7172 |

The model explains about 71.7% of the variation in selling price on the test data. Actual-vs-predicted and residual plots are in the notebook.

### Classification: sold on schedule?

The dataset had 1,776 labelled vehicles: 83.05% sold on schedule, 16.95% did not.

| Model | Accuracy | F1-score |
|---|---:|---:|
| Decision Tree | 71.3% | 0.536 |
| Balanced SVM | 62.9% | 0.506 |
| Balanced Logistic Regression | 58.7% | 0.513 |

**Best overall: Decision Tree.** The best model depends on the goal. If the aim is to catch vehicles that will *not* sell on time, Balanced Logistic Regression is the better choice (recall 58.3%, against 28.3%), even though its accuracy is lower. Accuracy alone would be a poor guide here, since always predicting "sold" would score about 83%.

## Limitations and next steps

- Linear Regression is a simple baseline. Tree-based models and feature engineering could improve R².
- Minority-class detection is still weak. Next: stratified cross-validation, resampling, and error analysis on unseen data.
- The dataset is small (1,815 rows), so results may not generalize.

## Files

| File | Contents |
|---|---|
| [Used_vechicle_Regression.ipynb](Used_vechicle_Regression.ipynb) | EDA, cleaning, pipeline, Linear Regression, residual analysis |
| [Used_vechicle_classification.ipynb](Used_vechicle_classification.ipynb) | Target creation, three classifiers, class imbalance, model selection |
| [used_vehicle_data.csv](used_vehicle_data.csv) | Dataset |

## Run it

```bash
pip install pandas scikit-learn seaborn matplotlib jupyter
jupyter notebook
```

## Author

Vishvaja Umasankar. Master's in Artificial Intelligence Design and Development, Seneca Polytechnic.
[LinkedIn](https://linkedin.com/in/vishvaja-umasankar-52933a180)
