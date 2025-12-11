# Credit Card Fraud Detection Using Machine Learning

This project trains and compares multiple machine learning models (KNN, Logistic Regression, SVM, Decision Tree) to detect credit card fraud using the Kaggle `creditcard.csv` dataset.

## Files added
- `train.py` : End-to-end training and evaluation script.
- `requirements.txt` : Python dependencies.

## Dataset
Download `creditcard.csv` from Kaggle (https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it at `data/creditcard.csv` relative to the project root.

Project layout:
```
./
  data/creditcard.csv   # user-provided
  train.py
  requirements.txt
  README.md
  outputs/              # created by script (plots, results, model)
```

## Quick start
Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/Scripts/activate   # on Windows PowerShell use: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the training (expects `data/creditcard.csv`):

```bash
python train.py
```

The script will:
- load and preprocess the dataset
- handle class imbalance by Random Undersampling by default
- train KNN, Logistic Regression, SVM, and Decision Tree
- evaluate each model and save `outputs/results.csv`
- save ROC and PR plots to `outputs/` and the best model to `outputs/best_model.joblib`

If you want to use SMOTE instead of undersampling, edit the `SAMPLING_STRATEGY` variable inside `train.py`.

## Notes
- SVM and KNN can be slow on large data; the script trains on an undersampled set for speed. Adjust sampling or subsample sizes in `train.py` as needed.
- If you want to integrate with Kaggle API to download the dataset automatically, provide your Kaggle API credentials and I can add that step.
