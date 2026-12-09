# Predicting Highly Rated Steam Games

Can a game's store-page metadata predict whether players will rate it highly? This project uses about 27,000 Steam games to classify each one as highly rated (at least 80% positive reviews) or not, and tests three hypotheses about indie, story-driven and competitive games. Built as a Master's course project (Introduction to Data Science).

## Stack

- Python 3.11, pandas, NumPy, Matplotlib
- scikit-learn (Logistic Regression, Decision Tree, StandardScaler, ROC / confusion-matrix evaluation)

## Results

Test set (20% stratified hold-out, 2,333 games):

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Majority-class baseline | 0.541 | – |
| Logistic Regression | 0.606 | 0.631 |
| Decision Tree (depth 6) | **0.635** | **0.676** |

| Hypothesis | Result |
|---|---|
| H1: metadata beats a majority-class baseline | Supported, but the signal is weak |
| H2: indie and story-driven games are more often highly rated | Supported (positive coefficients, higher medians) |
| H3: competitive (racing / e-sports) games are less often highly rated | Weakly supported (small negative coefficient) |

## Features

- Cleaning: non-game software removed, games with fewer than 50 ratings dropped, price outliers above the 99th percentile removed
- Merge with SteamSpy tag data and feature engineering (`is_indie`, `is_storylike`, `is_competitive`, log popularity, release year)
- Group comparisons and a balanced indie vs non-indie boxplot
- Majority-class baseline, Logistic Regression (standardised coefficients) and a shallow Decision Tree with class weighting
- Confusion matrices, ROC curves and a decision-tree visualisation
- Discussion of the limitations (overlapping classes, subjective reviews, label threshold)

## Getting started

1. Download `steam.csv` and `steamspy_tag_data.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/nikdavis/steam-store-games) and place them in a `data/` folder.

2. Install the dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

3. Open `steam_rating_prediction.ipynb` and run all cells (takes a few seconds).

## Project structure

```
Steam_Rating_Prediction/
├── steam_rating_prediction.ipynb   # cleaning, EDA, models, evaluation, hypotheses
├── data/                           # put the two Kaggle CSV files here (not included)
├── requirements.txt
└── README.md
```

## Dataset

[Steam Store Games (Clean dataset)](https://www.kaggle.com/datasets/nikdavis/steam-store-games) (nikdavis) on Kaggle: about 27,000 games collected from the Steam and SteamSpy APIs (games released up to 2019). The files are not included in this repository; download them from Kaggle.
