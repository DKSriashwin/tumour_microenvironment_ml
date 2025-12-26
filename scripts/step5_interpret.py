"""
STEP 5: Feature Importance Analysis and Biological Interpretation
==================================================================
This script extracts feature importance from the Random Forest model
and visualizes the most important features for tumor classification.

Since we're using PCA components, the features represent principal components
that capture patterns of gene expression variation. The most important
components are those that best distinguish tumor from normal samples.

Author: ML Pipeline for Cancer RNA-Seq Classification
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION: Define paths relative to script location
# ============================================================================
# Get the absolute path of the script directory
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent  # Go up one level from scripts/ to project root
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# File paths
RF_MODEL_FILE = RESULTS_DIR / "random_forest_model.pkl"
FEATURES_FILE = DATA_DIR / "preprocessed_features.csv"
FEATURE_IMPORTANCE_PLOT = RESULTS_DIR / "feature_importance.png"

# ============================================================================
# STEP 5.1: Load Random Forest model and feature names
# ============================================================================
print("=" * 70)
print("STEP 5: FEATURE IMPORTANCE ANALYSIS")
print("=" * 70)

# Check if files exist
if not RF_MODEL_FILE.exists():
    print(f"\n❌ ERROR: Random Forest model not found at {RF_MODEL_FILE}")
    print("Please run step3_train.py first to train the model")
    exit(1)

if not FEATURES_FILE.exists():
    print(f"\n❌ ERROR: Preprocessed features file not found at {FEATURES_FILE}")
    print("Please run step2_preprocess.py first")
    exit(1)

# Load Random Forest model
print(f"\nLoading Random Forest model from: {RF_MODEL_FILE}")
with open(RF_MODEL_FILE, 'rb') as f:
    rf_model = pickle.load(f)
print("✅ Random Forest model loaded")

# Load feature names (PCA component names)
print(f"\nLoading feature names from: {FEATURES_FILE}")
df_features = pd.read_csv(FEATURES_FILE, index_col=0, nrows=1)  # Just get column names
feature_names = df_features.columns.tolist()
print(f"✅ Feature names loaded: {len(feature_names)} PCA components")

# ============================================================================
# STEP 5.2: Extract feature importance from Random Forest
# ============================================================================
print("\n" + "-" * 70)
print("EXTRACTING FEATURE IMPORTANCE")
print("-" * 70)

# Get feature importances from the trained Random Forest model
# Feature importance in Random Forest represents how much each feature
# contributes to reducing impurity across all trees in the forest
feature_importances = rf_model.feature_importances_

print(f"\nFeature importances extracted for {len(feature_importances)} features")

# Create a DataFrame for easier manipulation
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importances
})

# Sort by importance (descending)
importance_df = importance_df.sort_values('Importance', ascending=False)

# Display top 10 most important features
print(f"\nTop 10 Most Important Features (PCA Components):")
print("-" * 50)
for idx, row in importance_df.head(10).iterrows():
    print(f"  {row['Feature']:8s}: {row['Importance']:.6f} ({row['Importance']*100:.4f}%)")

# Calculate cumulative importance
cumulative_importance = importance_df['Importance'].cumsum()
print(f"\nCumulative Importance:")
print(f"  - Top 5 components:  {cumulative_importance.iloc[4]:.4f} ({cumulative_importance.iloc[4]*100:.2f}%)")
print(f"  - Top 10 components: {cumulative_importance.iloc[9]:.4f} ({cumulative_importance.iloc[9]*100:.2f}%)")
print(f"  - Top 20 components: {cumulative_importance.iloc[19]:.4f} ({cumulative_importance.iloc[19]*100:.2f}%)")

# ============================================================================
# STEP 5.3: Create visualization of feature importance
# ============================================================================
print("\n" + "-" * 70)
print("CREATING FEATURE IMPORTANCE VISUALIZATION")
print("-" * 70)

# Set up the plot
plt.figure(figsize=(12, 8))

# Plot top 20 features
top_n = 20
top_features = importance_df.head(top_n)

# Create bar plot
bars = plt.barh(range(len(top_features)), top_features['Importance'].values, 
                color='steelblue', edgecolor='navy', linewidth=1.5)

# Customize the plot
plt.yticks(range(len(top_features)), top_features['Feature'].values)
plt.xlabel('Feature Importance', fontsize=12, fontweight='bold')
plt.ylabel('PCA Component', fontsize=12, fontweight='bold')
plt.title(f'Top {top_n} Most Important Features for Tumor Classification\n(Random Forest Feature Importance)', 
          fontsize=14, fontweight='bold', pad=20)

# Add value labels on bars
for i, (idx, row) in enumerate(top_features.iterrows()):
    plt.text(row['Importance'] + 0.001, i, f'{row["Importance"]:.4f}', 
             va='center', fontsize=9)

# Invert y-axis to show highest importance at top
plt.gca().invert_yaxis()

# Add grid for better readability
plt.grid(axis='x', alpha=0.3, linestyle='--')

# Adjust layout to prevent label cutoff
plt.tight_layout()

# Ensure results directory exists
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Save the plot
plt.savefig(FEATURE_IMPORTANCE_PLOT, dpi=300, bbox_inches='tight')
print(f"✅ Feature importance plot saved to: {FEATURE_IMPORTANCE_PLOT}")

# Also create a summary plot showing all components
plt.figure(figsize=(14, 6))
plt.plot(range(1, len(importance_df) + 1), importance_df['Importance'].values, 
         marker='o', markersize=4, linewidth=2, color='crimson')
plt.xlabel('PCA Component (ranked by importance)', fontsize=12, fontweight='bold')
plt.ylabel('Feature Importance', fontsize=12, fontweight='bold')
plt.title('Feature Importance Across All PCA Components\n(Random Forest)', 
          fontsize=14, fontweight='bold', pad=20)
plt.grid(alpha=0.3, linestyle='--')
plt.tight_layout()

# Save the full plot
full_plot_file = RESULTS_DIR / "feature_importance_all.png"
plt.savefig(full_plot_file, dpi=300, bbox_inches='tight')
print(f"✅ Full feature importance plot saved to: {full_plot_file}")

# ============================================================================
# STEP 5.4: Biological Interpretation
# ============================================================================
print("\n" + "-" * 70)
print("BIOLOGICAL INTERPRETATION")
print("-" * 70)

"""
BIOLOGICAL INTERPRETATION OF FEATURE IMPORTANCE
================================================

1. WHAT ARE PCA COMPONENTS?
   - Principal Component Analysis (PCA) transforms high-dimensional gene expression
     data into a smaller set of components that capture the most variation
   - Each component is a linear combination of all genes
   - PC1 captures the most variation, PC2 the second most, and so on

2. WHAT DOES FEATURE IMPORTANCE MEAN?
   - Feature importance from Random Forest indicates how much each PCA component
     contributes to distinguishing tumor from normal samples
   - Higher importance = the component contains more information relevant to
     tumor classification

3. BIOLOGICAL SIGNIFICANCE:
   - The most important PCA components likely capture:
     * Tumor-specific gene expression patterns
     * Pathways dysregulated in cancer (e.g., cell cycle, apoptosis, immune response)
     * Tumor microenvironment signatures (immune cells, stromal cells, etc.)
     * Metabolic reprogramming characteristic of cancer cells

4. TUMOR MICROENVIRONMENT CONNECTION:
   - RNA-Seq data captures expression from all cells in the sample
   - Important components may reflect:
     * Tumor cell intrinsic features (oncogenes, tumor suppressors)
     * Immune cell infiltration (T cells, B cells, macrophages)
     * Stromal components (fibroblasts, endothelial cells)
     * Angiogenesis and extracellular matrix remodeling

5. CLINICAL RELEVANCE:
   - Components with high importance could be used as biomarkers
   - They may represent molecular subtypes or prognostic signatures
   - Understanding which components matter helps identify key biological processes
     driving tumor development

6. LIMITATIONS:
   - PCA components are not directly interpretable as individual genes
   - To identify specific genes, one would need to examine the PCA loadings
   - The components represent patterns, not individual gene contributions
"""

print("\nTop 5 Most Important Components and Their Potential Biological Meaning:")
print("-" * 70)

for i, (idx, row) in enumerate(importance_df.head(5).iterrows(), 1):
    component = row['Feature']
    importance = row['Importance']
    
    print(f"\n{i}. {component} (Importance: {importance:.6f})")
    if component == 'PC1':
        print("   → Likely captures the largest source of variation between tumor and normal")
        print("     May represent core tumorigenic pathways or major cell type differences")
    elif component == 'PC2':
        print("   → Second most important variation, orthogonal to PC1")
        print("     May capture immune infiltration or stromal signatures")
    else:
        print("   → Important for classification, may represent:")
        print("     - Specific molecular subtypes")
        print("     - Tumor microenvironment features")
        print("     - Metabolic or signaling pathway differences")

# ============================================================================
# STEP 5.5: Save feature importance data
# ============================================================================
print("\n" + "-" * 70)
print("SAVING FEATURE IMPORTANCE DATA")
print("-" * 70)

# Save importance data to CSV
importance_csv = RESULTS_DIR / "feature_importance.csv"
importance_df.to_csv(importance_csv, index=False)
print(f"✅ Feature importance data saved to: {importance_csv}")

# ============================================================================
# STEP 5.6: Summary
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5 COMPLETE: FEATURE IMPORTANCE ANALYZED")
print("=" * 70)
print(f"\nSummary:")
print(f"  - Total features analyzed: {len(importance_df)}")
print(f"  - Most important component: {importance_df.iloc[0]['Feature']} "
      f"(importance: {importance_df.iloc[0]['Importance']:.6f})")
print(f"  - Top 10 components account for: {cumulative_importance.iloc[9]*100:.2f}% of total importance")
print(f"\nFiles created:")
print(f"  - Feature importance plot: {FEATURE_IMPORTANCE_PLOT}")
print(f"  - Full importance plot: {full_plot_file}")
print(f"  - Importance data (CSV): {importance_csv}")
print(f"\nNext step: Review the README.md for complete project documentation")

