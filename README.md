# Titanic: Machine Learning from Disaster

A Random Forest classifier that predicts which passengers survived the Titanic, built for the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic).

## Results

| Submission | Model | Validation accuracy | Kaggle public score |
|---|---|---|---|
| 1 | Random Forest, `max_depth=3`, 7 features | 0.816 (single split) | **0.78229** |
| 2 | Random Forest, `max_depth=10`, 7 features | 0.829 (5-fold CV mean) | 0.77272 |

The two public scores differ by only 2 passengers out of about 209 on the public leaderboard. Fold scores vary by up to 9%, so tuning hyperparameters alone gives little reliable gain. The next improvements should come from feature engineering.

## Approach

1. **Missing values**
   - `Age`: fill with the median of the training set
   - `Fare` (1 missing value in test): fill with the median of the training set, because fares are skewed by a few very expensive tickets
   - `Embarked` (2 missing values in train): fill with the most common port, `S`
   - `Cabin`: dropped, because 77% of its values are missing

   All fill values come from the training set only, so no test data leaks into training.
2. **Encoding**: `Sex` is mapped to 0/1 and `Embarked` to 0/1/2. `Name` and `Ticket` are dropped because almost every passenger has a unique value.
3. **Features**: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`
4. **Validation**: an 80/20 train/validation split. With unlimited depth the model reaches 0.98 accuracy on the training split but only 0.83 on validation, which shows overfitting. `max_depth=3` brings training accuracy down to 0.84, close to its validation accuracy of 0.82.
5. **Final model**: retrained on all 891 training rows, then used to predict the 418 test passengers.

## Project structure

```
.
├── data/titanic/      # Kaggle data (not tracked in git)
├── src/
│   ├── main.ipynb     # full pipeline: preprocessing, training, submission
│   └── submission.csv # latest predictions
├── pyproject.toml
└── uv.lock
```

## Getting started

The project uses [uv](https://docs.astral.sh/uv/) and requires Python 3.11 or later.

```bash
git clone https://github.com/hugnk1005/Titanic.git
cd Titanic
uv sync
```

Kaggle's rules don't allow redistributing the competition data, so `data/` isn't in this repo. Download `train.csv`, `test.csv` and `gender_submission.csv` from the [competition data page](https://www.kaggle.com/competitions/titanic/data), and put them in `data/titanic/`.

Then open `src/main.ipynb` and choose **Restart & Run All**. The notebook writes `src/submission.csv`.

## Next steps

- [x] Choose hyperparameters with k-fold cross-validation instead of a single split
- [ ] Extract titles (Mr, Mrs, Miss, ...) from `Name`
- [ ] Add a `FamilySize = SibSp + Parch + 1` feature
- [ ] Add a "has cabin" flag instead of dropping `Cabin` entirely
