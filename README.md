# Athlete–Coach Fit Prediction

**Can a player's other attributes predict whether they suit a high-pressing coach?**
Nine machine-learning and deep-learning models compared on 91,672 football players.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YinkaAjao/AI-Driven-Athlete-Coach-Fit-Prediction/blob/main/Athlete_Coach_Fit_Prediction_using_Machine_Learning_and_Deep_Learning.ipynb)
· [Video walkthrough](https://youtu.be/PBx9sp5P5sU) · [Report](https://docs.google.com/document/d/1s-eFYZ-TfSlpodfWiel6CwJMj_9XaEuKLX9LQHflv5M/edit?usp=sharing)

## The problem

Scouting is not only "is this player good?" but "does this player fit how our coach plays?" A player who doesn't fit the system underperforms, and the transfer fee is wasted. This project asks whether that fit can be predicted for one common system: **high pressing**.

## Data and target

- **Dataset:** 91,672 players, 88 columns of Football Manager–style attributes (technical, mental, physical and hidden), plus age, position, foot and appearances.
- **Target:** a player is a **High-Pressing Fit** if the sum of four core pressing attributes (Work Rate, Stamina, Aggression, Teamwork) is in the top 30% of the dataset.
- **No leakage:** those four attributes, and the score built from them, are removed from the inputs, so the model must infer pressing fit from the *other* attributes. Identifiers and free text (name, club, media description, transfer value) are dropped too.
- **Pipeline:** stratified 80/20 split *before* any preprocessing; median imputation + scaling for numeric features and one-hot encoding for categorical ones, in a scikit-learn `ColumnTransformer` fitted on the training set only.

## Results

Ranked by F1-score on the held-out test set (the classes are 70/30, so F1 says more than accuracy):

| # | Model | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|---|
| 3 | Random Forest (default) | 0.860 | **0.762** | 0.839 | 0.698 |
| 4 | Random Forest (grid-searched) | 0.860 | **0.762** | 0.839 | 0.698 |
| 6 | Shallow neural network (32 units) | 0.849 | 0.752 | 0.792 | **0.716** |
| 5 | Gradient Boosting | 0.849 | 0.749 | 0.799 | 0.705 |
| 2 | SVM (RBF kernel) | 0.852 | 0.748 | 0.822 | 0.686 |
| 7 | Deep regularised network (128-64-32, L2 + dropout) | 0.847 | 0.744 | 0.801 | 0.695 |
| 1 | Logistic Regression (baseline) | 0.842 | 0.741 | 0.781 | 0.705 |
| 9 | Autoencoder pre-training + frozen encoder (tabular transfer learning) | 0.839 | 0.717 | 0.820 | 0.636 |
| 8 | 1D CNN over the attribute vector | 0.818 | 0.701 | 0.738 | 0.667 |

## What I learned

- **Tree ensembles win on tabular data.** A default Random Forest beat every neural network, and grid search (depth, number of trees) chose the default settings anyway.
- **Depth didn't help.** The shallow network edged out the deep regularised one. Regularisation closed the gap between training and validation loss but didn't raise the test score.
- **Image ideas don't transfer cleanly to tables.** The 1D CNN assumes neighbouring columns are related, which isn't true of an attribute list, and it came last. Autoencoder pre-training gave good precision but the lowest recall of the top models.
- **The label is a proxy.** "Top 30% of four attributes" stands in for real fit. It tests whether pressing ability can be inferred from a player's other traits, not whether a player succeeded under a pressing coach.

## Next version

- Replace the proxy label with real outcomes: minutes played and ratings after joining a pressing team.
- Explain predictions with SHAP: which attributes make a player a pressing fit?
- Serve the best model behind a small API and use it in [ScoutConnect](https://github.com/YinkaAjao/ScoutConnect-mobile_app), so scouts can filter players by tactical fit.

## Run it

Click **Open in Colab** above, or locally:

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib seaborn jupyter
jupyter notebook Athlete_Coach_Fit_Prediction_using_Machine_Learning_and_Deep_Learning.ipynb
```

The dataset `merged_players (1).csv` is in the repository. Random seeds are fixed.

**Stack:** Python · pandas · scikit-learn · TensorFlow/Keras · matplotlib · seaborn

---
By [Olayinka Ajao](https://github.com/YinkaAjao)
