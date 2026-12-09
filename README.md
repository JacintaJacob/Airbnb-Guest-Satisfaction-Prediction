# Airbnb-Guest-Satisfaction-Prediction
A machine learning model that predicts whether an Airbnb listing will earn a perfect (100%) review score. It uses listing details, host details, amenities and the listing's description text.

**Final model:** XGBoost, **0.828 AUC** and **78.1% accuracy** on a held-out evaluation set. It beat 5 other model types.

---

## Why it matters

A perfect rating is a strong signal of guest trust. Predicting which listings are likely to earn one shows what actually drives satisfaction: pricing, demand, host credibility and how the listing is described. Hosts and platforms can use those factors to improve weaker listings.

## Results

| Model | Validation AUC | Validation Accuracy |
|---|---|---|
| **XGBoost (final)** | **0.828** | **78.1%** |
| Random Forest | 0.751 | 72.9% |
| Bagging | 0.728 | 72.5% |
| Logistic Regression | 0.723 | 72.7% |
| k-Nearest Neighbors | 0.706 | 71.7% |
| Decision Tree | 0.673 | 71.5% |

## Dataset

- About 100,000 Airbnb listings with 69 raw columns: price, availability, host details, amenities and free-text descriptions
- Target: `perfect_rating_score` (YES/NO)
- Split: 80% model selection (70/30 inner train/validation) and 20% held-out final evaluation

The dataset is not included in this repository.

## Approach

### 1. Data cleaning
- Removed currency symbols and converted price fields to numbers
- Filled missing numeric values with the median, which holds up against outliers
- Converted True/False host and listing flags to 1/0

### 2. Feature engineering (257 features)
| Feature group | Count | What it captures |
|---|---|---|
| Numeric and ratio features | 29 | Price, capacity, availability, price per person, beds per bedroom, booking rate, host tenure |
| Binary and host features | 13 | Superhost status, identity verification, instant booking, responsiveness |
| One-hot categories | 49 | Room type, property type, city, cancellation policy, bed type |
| Amenity flags | 59 | One flag per amenity found in at least 5% of listings |
| Text features (TF-IDF + SVD) | 87 | Patterns in 8 text fields such as description, summary, house rules and host bio |
| Neighbourhood flags | 20 | Top 20 neighbourhoods |

I also added a KMeans clustering feature (k = 8) to group listings into market segments by price and availability.

### 3. Text features
The 8 free-text columns were vectorized with **TF-IDF** and reduced with **Truncated SVD**. This was the biggest single improvement: the `summary` and `space` fields alone added +0.044 AUC.

### 4. Feature selection
Mutual Information ranked every feature against the target. The baseline models used the top 100. XGBoost used the full set and relied on its built-in regularization and column subsampling.

### 5. Modeling and validation
- Trained and tuned 6 model families with a **nested holdout design**, so the performance estimates aren't inflated by tuning
- Tuned XGBoost's depth, learning rate and minimum child weight, using early stopping
- Tuned the decision threshold on the validation set in 0.001 steps instead of using the default 0.5
- Retrained the final model on train + validation data and generated predictions for the test set

## What didn't work
- **Very large TF-IDF vocabularies** made the data sparser without improving the score
- **Including every amenity** added noise, because most amenities are rare
- **Deep decision trees** overfit the training data
- **More neighbors in KNN** made the model less sensitive and lowered validation AUC

## Error analysis
Most mistakes happened when the observable signals disagreed with the real guest experience:
- Expensive superhost listings predicted as perfect when they weren't
- Fully booked listings read as popular, which doesn't guarantee perfect reviews
- Cheap listings with open calendars predicted as not perfect when they were

Cleanliness, noise and host communication aren't in the data, which limits any model trained on it.

## Tech stack
Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Jupyter

## Repository structure
```
├── airbnb_perfect_rating_prediction.ipynb   # Full pipeline: cleaning, features, models, predictions
├── requirements.txt
├── .gitignore
├── data/                                    # Put the CSV files here (not tracked)
└── README.md
```

## How to run
1. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Put `airbnb_train_x_2026.csv`, `airbnb_train_y_2026.csv` and `airbnb_test_x_2026.csv` in `data/`.
3. Open `airbnb_perfect_rating_prediction.ipynb` in Jupyter or Google Colab and run all cells. Predictions are saved to `output/test_predictions.csv`.
