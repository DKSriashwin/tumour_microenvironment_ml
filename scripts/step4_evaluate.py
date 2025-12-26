"""
STEP 4: Evaluate Machine Learning Models
=========================================
This script evaluates the trained models by:
1. Loading trained models and test data
2. Computing detailed performance metrics
3. Generating confusion matrices
4. Saving accuracy results to file

Author: ML Pipeline for Cancer RNA-Seq Classification
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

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
SVM_MODEL_FILE = RESULTS_DIR / "svm_model.pkl"
TEST_DATA_FILE = DATA_DIR / "test_data.pkl"
ACCURACY_FILE = RESULTS_DIR / "accuracy.txt"

# ============================================================================
# STEP 4.1: Load trained models and test data
# ============================================================================
print("=" * 70)
print("STEP 4: EVALUATING MACHINE LEARNING MODELS")
print("=" * 70)

# Check if files exist
if not RF_MODEL_FILE.exists():
    print(f"\n❌ ERROR: Random Forest model not found at {RF_MODEL_FILE}")
    print("Please run step3_train.py first to train the models")
    exit(1)

if not SVM_MODEL_FILE.exists():
    print(f"\n❌ ERROR: SVM model not found at {SVM_MODEL_FILE}")
    print("Please run step3_train.py first to train the models")
    exit(1)

if not TEST_DATA_FILE.exists():
    print(f"\n❌ ERROR: Test data not found at {TEST_DATA_FILE}")
    print("Please run step3_train.py first to generate test data")
    exit(1)

# Load models
print(f"\nLoading Random Forest model from: {RF_MODEL_FILE}")
with open(RF_MODEL_FILE, 'rb') as f:
    rf_model = pickle.load(f)
print("✅ Random Forest model loaded")

print(f"\nLoading SVM model from: {SVM_MODEL_FILE}")
with open(SVM_MODEL_FILE, 'rb') as f:
    svm_model = pickle.load(f)
print("✅ SVM model loaded")

# Load test data
print(f"\nLoading test data from: {TEST_DATA_FILE}")
with open(TEST_DATA_FILE, 'rb') as f:
    test_data = pickle.load(f)

X_test = test_data['X_test']
y_test = test_data['y_test']
X_train = test_data['X_train']
y_train = test_data['y_train']

print(f"✅ Test data loaded: {X_test.shape[0]} test samples")
print(f"✅ Training data loaded: {X_train.shape[0]} training samples")

# ============================================================================
# STEP 4.2: Make predictions on test set
# ============================================================================
print("\n" + "-" * 70)
print("MAKING PREDICTIONS ON TEST SET")
print("-" * 70)

# Random Forest predictions
print("\nGenerating Random Forest predictions...")
y_pred_rf = rf_model.predict(X_test)
print("✅ Random Forest predictions complete")

# SVM predictions
print("\nGenerating SVM predictions...")
y_pred_svm = svm_model.predict(X_test)
print("✅ SVM predictions complete")

# ============================================================================
# STEP 4.3: Calculate performance metrics
# ============================================================================
print("\n" + "-" * 70)
print("CALCULATING PERFORMANCE METRICS")
print("-" * 70)

# Random Forest metrics
accuracy_rf = accuracy_score(y_test, y_pred_rf)
precision_rf = precision_score(y_test, y_pred_rf, average='binary', pos_label=1)
recall_rf = recall_score(y_test, y_pred_rf, average='binary', pos_label=1)
f1_rf = f1_score(y_test, y_pred_rf, average='binary', pos_label=1)
cm_rf = confusion_matrix(y_test, y_pred_rf)

# SVM metrics
accuracy_svm = accuracy_score(y_test, y_pred_svm)
precision_svm = precision_score(y_test, y_pred_svm, average='binary', pos_label=1)
recall_svm = recall_score(y_test, y_pred_svm, average='binary', pos_label=1)
f1_svm = f1_score(y_test, y_pred_svm, average='binary', pos_label=1)
cm_svm = confusion_matrix(y_test, y_pred_svm)

# ============================================================================
# STEP 4.4: Display results
# ============================================================================
print("\n" + "=" * 70)
print("PERFORMANCE METRICS")
print("=" * 70)

# Random Forest Results
print("\n" + "-" * 70)
print("RANDOM FOREST CLASSIFIER")
print("-" * 70)
print(f"\nAccuracy:  {accuracy_rf:.4f} ({accuracy_rf*100:.2f}%)")
print(f"Precision: {precision_rf:.4f} ({precision_rf*100:.2f}%)")
print(f"Recall:    {recall_rf:.4f} ({recall_rf*100:.2f}%)")
print(f"F1-Score:  {f1_rf:.4f} ({f1_rf*100:.2f}%)")

print(f"\nConfusion Matrix:")
print(f"                Predicted")
print(f"                Normal  Tumor")
print(f"Actual Normal   {cm_rf[0,0]:6d}  {cm_rf[0,1]:5d}")
print(f"        Tumor   {cm_rf[1,0]:6d}  {cm_rf[1,1]:5d}")

# Calculate additional metrics from confusion matrix
tn_rf, fp_rf, fn_rf, tp_rf = cm_rf.ravel()
specificity_rf = tn_rf / (tn_rf + fp_rf) if (tn_rf + fp_rf) > 0 else 0
print(f"\nSpecificity (True Negative Rate): {specificity_rf:.4f} ({specificity_rf*100:.2f}%)")
print(f"Sensitivity (True Positive Rate): {recall_rf:.4f} ({recall_rf*100:.2f}%)")

# SVM Results
print("\n" + "-" * 70)
print("SUPPORT VECTOR MACHINE (SVM) - RBF KERNEL")
print("-" * 70)
print(f"\nAccuracy:  {accuracy_svm:.4f} ({accuracy_svm*100:.2f}%)")
print(f"Precision: {precision_svm:.4f} ({precision_svm*100:.2f}%)")
print(f"Recall:    {recall_svm:.4f} ({recall_svm*100:.2f}%)")
print(f"F1-Score:  {f1_svm:.4f} ({f1_svm*100:.2f}%)")

print(f"\nConfusion Matrix:")
print(f"                Predicted")
print(f"                Normal  Tumor")
print(f"Actual Normal   {cm_svm[0,0]:6d}  {cm_svm[0,1]:5d}")
print(f"        Tumor   {cm_svm[1,0]:6d}  {cm_svm[1,1]:5d}")

# Calculate additional metrics from confusion matrix
tn_svm, fp_svm, fn_svm, tp_svm = cm_svm.ravel()
specificity_svm = tn_svm / (tn_svm + fp_svm) if (tn_svm + fp_svm) > 0 else 0
print(f"\nSpecificity (True Negative Rate): {specificity_svm:.4f} ({specificity_svm*100:.2f}%)")
print(f"Sensitivity (True Positive Rate): {recall_svm:.4f} ({recall_svm*100:.2f}%)")

# ============================================================================
# STEP 4.5: Detailed Classification Reports
# ============================================================================
print("\n" + "-" * 70)
print("DETAILED CLASSIFICATION REPORTS")
print("-" * 70)

print("\nRandom Forest - Classification Report:")
print(classification_report(y_test, y_pred_rf, 
                          target_names=['Normal', 'Tumor'],
                          digits=4))

print("\nSVM - Classification Report:")
print(classification_report(y_test, y_pred_svm,
                          target_names=['Normal', 'Tumor'],
                          digits=4))

# ============================================================================
# STEP 4.6: Save accuracy results to file
# ============================================================================
print("\n" + "-" * 70)
print("SAVING RESULTS TO FILE")
print("-" * 70)

# Ensure results directory exists
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Create a formatted results string
results_text = """
""" + "=" * 70 + """
CANCER RNA-SEQ CLASSIFICATION - MODEL EVALUATION RESULTS
""" + "=" * 70 + """

Test Set Size: {} samples
Evaluation Date: {}

----------------------------------------------------------------------
RANDOM FOREST CLASSIFIER
----------------------------------------------------------------------

Accuracy:  {:.4f} ({:.2f}%)
Precision: {:.4f} ({:.2f}%)
Recall:    {:.4f} ({:.2f}%)
F1-Score:  {:.4f} ({:.2f}%)
Specificity: {:.4f} ({:.2f}%)

Confusion Matrix:
                Predicted
                Normal  Tumor
Actual Normal   {:6d}  {:5d}
        Tumor   {:6d}  {:5d}

----------------------------------------------------------------------
SUPPORT VECTOR MACHINE (SVM) - RBF KERNEL
----------------------------------------------------------------------

Accuracy:  {:.4f} ({:.2f}%)
Precision: {:.4f} ({:.2f}%)
Recall:    {:.4f} ({:.2f}%)
F1-Score:  {:.4f} ({:.2f}%)
Specificity: {:.4f} ({:.2f}%)

Confusion Matrix:
                Predicted
                Normal  Tumor
Actual Normal   {:6d}  {:5d}
        Tumor   {:6d}  {:5d}

----------------------------------------------------------------------
INTERPRETATION
----------------------------------------------------------------------

Accuracy: Overall percentage of correct predictions
Precision: Of predicted tumors, how many are actually tumors
Recall: Of actual tumors, how many were correctly identified
F1-Score: Harmonic mean of precision and recall
Specificity: Of actual normal samples, how many were correctly identified

Confusion Matrix:
- True Negative (TN): Normal samples correctly predicted as Normal
- False Positive (FP): Normal samples incorrectly predicted as Tumor
- False Negative (FN): Tumor samples incorrectly predicted as Normal
- True Positive (TP): Tumor samples correctly predicted as Tumor

""".format(
    len(y_test),
    pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
    # Random Forest
    accuracy_rf, accuracy_rf*100,
    precision_rf, precision_rf*100,
    recall_rf, recall_rf*100,
    f1_rf, f1_rf*100,
    specificity_rf, specificity_rf*100,
    cm_rf[0,0], cm_rf[0,1],
    cm_rf[1,0], cm_rf[1,1],
    # SVM
    accuracy_svm, accuracy_svm*100,
    precision_svm, precision_svm*100,
    recall_svm, recall_svm*100,
    f1_svm, f1_svm*100,
    specificity_svm, specificity_svm*100,
    cm_svm[0,0], cm_svm[0,1],
    cm_svm[1,0], cm_svm[1,1]
)

# Save to file
with open(ACCURACY_FILE, 'w') as f:
    f.write(results_text)

print(f"✅ Results saved to: {ACCURACY_FILE}")

# ============================================================================
# STEP 4.7: Summary
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4 COMPLETE: MODELS EVALUATED")
print("=" * 70)

# Determine best model
if accuracy_rf > accuracy_svm:
    best_model = "Random Forest"
    best_accuracy = accuracy_rf
elif accuracy_svm > accuracy_rf:
    best_model = "SVM"
    best_accuracy = accuracy_svm
else:
    best_model = "Tie"
    best_accuracy = accuracy_rf

print(f"\nBest performing model: {best_model}")
print(f"Best accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")

print(f"\nResults saved to: {ACCURACY_FILE}")
print(f"\nNext step: Run step5_interpret.py for feature importance analysis")

