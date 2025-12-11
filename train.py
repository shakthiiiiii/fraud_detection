"""
train.py
End-to-end script to load the creditcard dataset, preprocess, handle imbalance,
train multiple classifiers and save evaluation artifacts.

Place `creditcard.csv` in `data/creditcard.csv`.
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Optional balancing
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE

OUTPUT_DIR = "outputs"
DATA_PATH = os.path.join("data", "creditcard.csv")
RANDOM_STATE = 42

def ensure_outdir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Please place creditcard.csv there.")
    df = pd.read_csv(path)
    return df


def preprocess(df):
    df = df.copy()
    # Features: V1..V28 (already PCA), plus 'Time' and 'Amount'
    features = [c for c in df.columns if c != 'Class']
    X = df[features].copy()
    y = df['Class']

    # Scale 'Amount' and 'Time'
    scaler = StandardScaler()
    # assign with .loc to avoid SettingWithCopyWarning
    X.loc[:, ['Time', 'Amount']] = scaler.fit_transform(X[['Time', 'Amount']])

    return X, y, scaler


def balance_data(X, y, method='undersample'):
    """Return X_res, y_res
    method: 'undersample' or 'smote' or None"""
    if method == 'undersample':
        rus = RandomUnderSampler(random_state=RANDOM_STATE)
        X_res, y_res = rus.fit_resample(X, y)
    elif method == 'smote':
        sm = SMOTE(random_state=RANDOM_STATE)
        X_res, y_res = sm.fit_resample(X, y)
    else:
        X_res, y_res = X, y
    return X_res, y_res


def train_and_evaluate(models, X_train, y_train, X_test, y_test):
    results = []
    plt.figure(figsize=(8,6))
    for name, clf in models.items():
        print(f"Training {name}...")
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        if hasattr(clf, "predict_proba"):
            y_proba = clf.predict_proba(X_test)[:,1]
        else:
            # fallback to decision function
            try:
                y_proba = clf.decision_function(X_test)
            except Exception:
                y_proba = np.zeros_like(y_test)

        auc = roc_auc_score(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)

        print(f"{name} ROC AUC: {auc:.4f}  AP: {ap:.4f}")
        print(classification_report(y_test, y_pred, digits=4))

        # Save classification report to text file
        report_text = classification_report(y_test, y_pred, digits=4)
        report_path = os.path.join(OUTPUT_DIR, f"{name}_report.txt")
        with open(report_path, 'w') as fh:
            fh.write(f"Model: {name}\n\n")
            fh.write(f"ROC AUC: {auc:.6f}\n")
            fh.write(f"Average Precision (AP): {ap:.6f}\n\n")
            fh.write(report_text)
        print(f"Saved classification report to {report_path}")

        # Confusion matrix plot
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f'{name} Confusion Matrix')
        cm_path = os.path.join(OUTPUT_DIR, f"{name}_confusion.png")
        plt.savefig(cm_path)
        plt.close()
        print(f"Saved confusion matrix to {cm_path}")

        # Precision-Recall curve
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        plt.figure(figsize=(6,5))
        plt.plot(recall, precision, label=f'AP={ap:.3f}')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'{name} Precision-Recall Curve')
        plt.legend()
        pr_path = os.path.join(OUTPUT_DIR, f"{name}_pr.png")
        plt.savefig(pr_path)
        plt.close()
        print(f"Saved Precision-Recall curve to {pr_path}")

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

        # Save per-model results
        results.append({
            'model': name,
            'roc_auc': auc,
            'avg_precision': ap
        })

    plt.plot([0,1],[0,1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend()
    roc_path = os.path.join(OUTPUT_DIR, 'roc_curves.png')
    plt.savefig(roc_path)
    print(f"Saved ROC curves to {roc_path}")

    return pd.DataFrame(results)


def main():
    ensure_outdir()
    print("Loading data...")
    df = load_data()
    X, y, scaler = preprocess(df)

    # For speed and clear comparison, we undersample to balanced classes (default).
    # Change method to 'smote' or None if you prefer.
    SAMPLING_METHOD = 'undersample'  # 'smote' | 'undersample' | None

    # Split first so the test set remains representative of the real (imbalanced) distribution.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )

    print("Before balancing, training class distribution:")
    print(pd.Series(y_train).value_counts())

    # Balance only the training set to avoid leaking class distribution into the test set
    X_train, y_train = balance_data(X_train, y_train, method=SAMPLING_METHOD)
    print("After balancing, training class distribution:")
    print(pd.Series(y_train).value_counts())

    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE),
        'DecisionTree': DecisionTreeClassifier(class_weight='balanced', random_state=RANDOM_STATE),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'SVM': SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=RANDOM_STATE)
    }

    results_df = train_and_evaluate(models, X_train, y_train, X_test, y_test)
    results_csv = os.path.join(OUTPUT_DIR, 'results.csv')
    results_df.to_csv(results_csv, index=False)
    print(f"Saved results to {results_csv}")

    # Pick best by roc_auc (evaluated on the held-out test set)
    best_idx = results_df['roc_auc'].idxmax()
    best_model_name = results_df.loc[best_idx, 'model']
    print(f"Best model: {best_model_name}")

    # Refit best model on the balanced training data and save
    best_clf = models[best_model_name]
    print(f"Refitting best model {best_model_name} on balanced training data and saving...")
    best_clf.fit(X_train, y_train)
    model_path = os.path.join(OUTPUT_DIR, 'best_model.joblib')
    joblib.dump({'model': best_clf, 'scaler': scaler}, model_path)
    print(f"Saved best model and scaler to {model_path}")

if __name__ == '__main__':
    main()
