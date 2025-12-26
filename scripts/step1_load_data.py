"""
STEP 1: Load and Validate Data
================================
This script loads the gene expression data and labels, validates file existence,
merges them, and converts labels to binary classification (Tumor vs Normal).

Author: ML Pipeline for Cancer RNA-Seq Classification
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================================
# CONFIGURATION: Define paths relative to script location
# ============================================================================
# Get the absolute path of the script directory
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent  # Go up one level from scripts/ to project root
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# File paths
DATA_FILE = DATA_DIR / "data.csv"
LABELS_FILE = DATA_DIR / "labels.csv"
OUTPUT_FILE = DATA_DIR / "merged_data.csv"

# ============================================================================
# STEP 1.1: Print absolute paths and check file existence
# ============================================================================
print("=" * 70)
print("STEP 1: LOADING AND VALIDATING DATA")
print("=" * 70)
print(f"\nProject root directory: {PROJECT_ROOT}")
print(f"Data directory: {DATA_DIR}")
print(f"Results directory: {RESULTS_DIR}")
print(f"\nLooking for data file: {DATA_FILE}")
print(f"Looking for labels file: {LABELS_FILE}")

# Check if files exist
if not DATA_FILE.exists():
    print(f"\n❌ ERROR: Data file not found at {DATA_FILE}")
    print("Please ensure data.csv exists in the data/ directory.")
    exit(1)

if not LABELS_FILE.exists():
    print(f"\n❌ ERROR: Labels file not found at {LABELS_FILE}")
    print("Please ensure labels.csv exists in the data/ directory.")
    exit(1)

print("\n✅ Both files found successfully!")

# ============================================================================
# STEP 1.2: Load the data files
# ============================================================================
print("\n" + "-" * 70)
print("Loading data files...")
print("-" * 70)

# Load gene expression data (samples x genes)
# Expected format: rows = samples, columns = genes (first column may be sample IDs)
print(f"\nLoading gene expression data from: {DATA_FILE}")
df_data = pd.read_csv(DATA_FILE, index_col=0)  # First column as index (sample IDs)
print(f"✅ Gene expression data loaded: {df_data.shape[0]} samples × {df_data.shape[1]} genes")

# Load labels
print(f"\nLoading labels from: {LABELS_FILE}")
df_labels = pd.read_csv(LABELS_FILE)
print(f"✅ Labels loaded: {df_labels.shape[0]} samples × {df_labels.shape[1]} columns")

# ============================================================================
# STEP 1.3: Preview the data
# ============================================================================
print("\n" + "-" * 70)
print("DATA PREVIEW")
print("-" * 70)
print("\nGene Expression Data (first 5 rows, first 5 columns):")
print(df_data.iloc[:5, :5])
print(f"\nGene Expression Data Shape: {df_data.shape}")
print(f"  - Samples (rows): {df_data.shape[0]}")
print(f"  - Genes (columns): {df_data.shape[1]}")

print("\nLabels Data:")
print(df_labels.head(10))
print(f"\nLabels Data Shape: {df_labels.shape}")
print(f"\nLabel column names: {list(df_labels.columns)}")

# ============================================================================
# STEP 1.4: Merge labels with gene expression data
# ============================================================================
print("\n" + "-" * 70)
print("MERGING DATA AND LABELS")
print("-" * 70)

# Identify the label column (usually 'label', 'type', 'sample_type', or similar)
# Check common column names
label_column = None
for col in df_labels.columns:
    if col.lower() in ['label', 'type', 'sample_type', 'class', 'tumor', 'status']:
        label_column = col
        break

if label_column is None:
    # If no standard name found, use the last column (assuming first is sample ID)
    label_column = df_labels.columns[-1]
    print(f"⚠️  Warning: No standard label column found. Using: '{label_column}'")

print(f"\nUsing label column: '{label_column}'")

# Get sample ID column from labels (usually first column)
sample_id_col = df_labels.columns[0]
print(f"Using sample ID column: '{sample_id_col}'")

# Create a mapping of sample ID to label
label_mapping = dict(zip(df_labels[sample_id_col], df_labels[label_column]))
print(f"\nLabel mapping created for {len(label_mapping)} samples")

# Map labels to gene expression data
# The index of df_data should match the sample IDs in labels
df_data['label'] = df_data.index.map(label_mapping)

# Check for samples without labels
missing_labels = df_data['label'].isna().sum()
if missing_labels > 0:
    print(f"\n⚠️  Warning: {missing_labels} samples have no matching label")
    # Remove samples without labels
    df_data = df_data.dropna(subset=['label'])
    print(f"Removed samples without labels. Remaining: {df_data.shape[0]} samples")

# ============================================================================
# STEP 1.5: Convert labels to binary (Tumor vs Normal)
# ============================================================================
print("\n" + "-" * 70)
print("CONVERTING LABELS TO BINARY (TUMOR vs NORMAL)")
print("-" * 70)

# Display unique label values
unique_labels = df_data['label'].unique()
print(f"\nUnique label values found: {unique_labels}")

# Convert labels to binary: Tumor = 1, Normal = 0
# Handle various label formats (case-insensitive)
label_mapping_binary = {}
for label in unique_labels:
    label_str = str(label).lower()
    if 'tumor' in label_str or 'tumour' in label_str or 'cancer' in label_str or 't' in label_str:
        label_mapping_binary[label] = 1
        print(f"  '{label}' → 1 (Tumor)")
    elif 'normal' in label_str or 'n' in label_str or 'control' in label_str:
        label_mapping_binary[label] = 0
        print(f"  '{label}' → 0 (Normal)")
    else:
        # Default: assume it's a tumor if unclear
        print(f"  ⚠️  Warning: Unclear label '{label}' - mapping to 1 (Tumor)")
        label_mapping_binary[label] = 1

# Apply binary mapping
df_data['label_binary'] = df_data['label'].map(label_mapping_binary)

# Count samples per class
class_counts = df_data['label_binary'].value_counts().sort_index()
print(f"\nClass distribution:")
print(f"  Normal (0): {class_counts.get(0, 0)} samples")
print(f"  Tumor (1):  {class_counts.get(1, 0)} samples")
print(f"  Total:      {len(df_data)} samples")

# ============================================================================
# STEP 1.6: Save merged data and display final summary
# ============================================================================
print("\n" + "-" * 70)
print("SAVING MERGED DATA")
print("-" * 70)

# Ensure results directory exists
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Save merged dataframe
df_data.to_csv(OUTPUT_FILE)
print(f"\n✅ Merged data saved to: {OUTPUT_FILE}")

# Final summary
print("\n" + "=" * 70)
print("STEP 1 COMPLETE: DATA LOADED AND VALIDATED")
print("=" * 70)
print(f"\nFinal dataset shape: {df_data.shape}")
print(f"  - Samples: {df_data.shape[0]}")
print(f"  - Features (genes): {df_data.shape[1] - 2}")  # Exclude 'label' and 'label_binary'
print(f"  - Label columns: 'label' (original), 'label_binary' (0=Normal, 1=Tumor)")
print(f"\nNext step: Run step2_preprocess.py to preprocess the data")

