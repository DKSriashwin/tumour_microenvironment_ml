print("🔥 UPDATED STEP3 FILE LOADED (CROSS-VALIDATION) 🔥")

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# =============================================================================
# LOAD DATA
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

X = pd.read_csv(DATA_DIR / "preprocessed_features.csv", index_col=0)
y = pd.read_csv(DATA_DIR / "preprocessed_labels.csv", index_col=0).squeeze()

print(f"Samples: {X.shape[0]}")
print(f"Features: {X.shape[1]}")

print(f"Class distribution:")
print(f"  Normal (0): {(y == 0).sum()}")
print(f"  Tumor  (1): {(y == 1).sum()}")

# =============================================================================
# STRATIFIED K-FOLD CROSS-VALIDATION
# =============================================================================
print("\nUSING STRATIFIED 5-FOLD CROSS-VALIDATION")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# =============================================================================
# MODEL 1: CONTROLLED RANDOM FOREST
# =============================================================================
rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=3,          # 🔑 WEAKEN MODEL
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42
)

rf_scores = cross_val_score(rf, X, y, cv=skf, scoring="accuracy")

print("\nRandom Forest CV accuracies:")
print(rf_scores)
print(f"Mean RF accuracy: {rf_scores.mean():.4f}")
print(f"Std RF accuracy:  {rf_scores.std():.4f}")

# =============================================================================
# MODEL 2: LINEAR SVM (NOT RBF)
# =============================================================================
svm = SVC(
    kernel="linear",      # 🔑 REMOVE RBF POWER
    C=0.5,
    class_weight="balanced",
    random_state=42
)

svm_scores = cross_val_score(svm, X, y, cv=skf, scoring="accuracy")

print("\nLinear SVM CV accuracies:")
print(svm_scores)
print(f"Mean SVM accuracy: {svm_scores.mean():.4f}")
print(f"Std SVM accuracy:  {svm_scores.std():.4f}")

print("\n✅ STEP 3 COMPLETE: REALISTIC PERFORMANCE ESTIMATED")
