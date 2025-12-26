print("🔥 UPDATED STEP2 FILE LOADED 🔥")

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"

INPUT_FILE = DATA_DIR / "merged_data.csv"
OUT_X = DATA_DIR / "preprocessed_features.csv"
OUT_Y = DATA_DIR / "preprocessed_labels.csv"

print("\nLoading merged data...")
df = pd.read_csv(INPUT_FILE, index_col=0)
print(f"Loaded: {df.shape}")

X = df.drop(columns=["label", "label_binary"])
y = df["label_binary"]

print("\nApplying variance filter...")
vt = VarianceThreshold(0.01)
X_v = vt.fit_transform(X)
X_v = pd.DataFrame(X_v, index=X.index)

print("\nStandardizing...")
scaler = StandardScaler()
X_s = scaler.fit_transform(X_v)

print("\nFORCING PCA TO 8 COMPONENTS")
pca = PCA(n_components=8, random_state=42)
X_pca = pca.fit_transform(X_s)

X_pca = pd.DataFrame(
    X_pca,
    index=X.index,
    columns=[f"PC{i+1}" for i in range(8)]
)

print(f"PCA components used: {X_pca.shape[1]}")
print(f"Variance explained: {pca.explained_variance_ratio_.sum()*100:.2f}%")

X_pca.to_csv(OUT_X)
y.to_csv(OUT_Y)

print("\n✅ STEP 2 COMPLETE – NEW PCA APPLIED")
