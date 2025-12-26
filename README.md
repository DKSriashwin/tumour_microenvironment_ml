# Cancer RNA-Seq Gene Expression Classification: Tumor vs Normal
## Machine Learning Pipeline with Tumor Microenvironment Analysis

---

## 📋 Project Overview

This project implements a complete machine learning pipeline for classifying cancer samples (Tumor vs Normal) using RNA-Sequencing (RNA-Seq) gene expression data from TCGA Pan-Cancer datasets. The pipeline integrates dimensionality reduction, multiple ML algorithms, and biological interpretation to identify key molecular features distinguishing tumor from normal tissue, with a focus on tumor microenvironment signatures.

### Key Features
- **Complete ML Pipeline**: From data loading to model evaluation
- **Dimensionality Reduction**: PCA-based feature extraction
- **Multiple Models**: Random Forest and SVM classifiers
- **Biological Interpretation**: Feature importance analysis
- **Tumor Microenvironment Focus**: Analysis of immune and stromal signatures
- **Beginner-Friendly**: Well-commented code with clear explanations

---

## 🎯 Project Goals

1. **Preprocess** high-dimensional gene expression data
2. **Reduce dimensionality** using PCA while preserving biological information
3. **Train ML models** to classify Tumor vs Normal samples
4. **Evaluate performance** using multiple metrics
5. **Interpret features** biologically in the context of tumor microenvironment

---

## 📁 Project Structure

```
tumour_microenvironment_ml/
│
├── data/
│   ├── data.csv              # Gene expression matrix (samples × genes)
│   ├── labels.csv            # Sample labels (Tumor/Normal)
│   ├── merged_data.csv       # Generated: Merged data with labels
│   ├── preprocessed_features.csv  # Generated: PCA-transformed features
│   ├── preprocessed_labels.csv    # Generated: Binary labels
│   └── test_data.pkl         # Generated: Train/test split data
│
├── scripts/
│   ├── step1_load_data.py    # Load and validate data
│   ├── step2_preprocess.py   # Preprocessing and PCA
│   ├── step3_train.py        # Train ML models
│   ├── step4_evaluate.py     # Evaluate models
│   └── step5_interpret.py    # Feature importance analysis
│
├── results/
│   ├── random_forest_model.pkl      # Trained Random Forest model
│   ├── svm_model.pkl                # Trained SVM model
│   ├── accuracy.txt                 # Evaluation results
│   ├── feature_importance.png       # Top features visualization
│   ├── feature_importance_all.png   # All features plot
│   └── feature_importance.csv       # Feature importance data
│
└── README.md                 # This file
```

---

## 🔬 Dataset Description

### Data Format

**data.csv**: Gene expression matrix
- **Rows**: Samples (e.g., TCGA patient samples)
- **Columns**: Genes (e.g., ~20,000 protein-coding genes)
- **Values**: RNA-Seq expression levels (typically log2-transformed TPM or FPKM)
- **First Column**: Sample IDs (used as index)

**labels.csv**: Sample annotations
- **First Column**: Sample IDs (must match data.csv)
- **Label Column**: Sample type (e.g., "Tumor", "Normal", "Primary Tumor", "Solid Tissue Normal")
- Automatically converted to binary: 0 = Normal, 1 = Tumor

### Data Source

This pipeline is designed for TCGA (The Cancer Genome Atlas) Pan-Cancer RNA-Seq data, but can work with any RNA-Seq gene expression dataset following the same format.

### Tumor Microenvironment Context

RNA-Seq data from tumor samples captures expression from:
- **Tumor cells**: Cancer cells with dysregulated gene expression
- **Immune cells**: T cells, B cells, macrophages, NK cells
- **Stromal cells**: Fibroblasts, endothelial cells
- **Normal cells**: Residual normal tissue

The ML models learn to distinguish these complex expression patterns between tumor and normal samples.

---

## 🚀 Getting Started

### Prerequisites

Install required Python packages:

```bash
pip install pandas numpy scikit-learn matplotlib
```

### Required Python Packages
- `pandas`: Data manipulation
- `numpy`: Numerical computations
- `scikit-learn`: Machine learning algorithms
- `matplotlib`: Visualization

### Data Preparation

1. Place your gene expression data in `data/data.csv`
   - Format: Samples as rows, genes as columns
   - First column should be sample IDs

2. Place your labels in `data/labels.csv`
   - Format: Sample IDs and label column
   - Labels will be automatically converted to binary (Tumor=1, Normal=0)

---

## 📊 Pipeline Workflow

### Step 1: Load and Validate Data
**Script**: `scripts/step1_load_data.py`

- Loads `data.csv` and `labels.csv`
- Validates file existence and data integrity
- Merges labels with expression data
- Converts labels to binary classification (Tumor vs Normal)
- Displays data preview and class distribution
- Saves merged data to `data/merged_data.csv`

**Run**:
```bash
python scripts/step1_load_data.py
```

**Output**: `data/merged_data.csv`

---

### Step 2: Preprocess Data
**Script**: `scripts/step2_preprocess.py`

- Separates features (genes) and labels
- Removes low-variance genes using VarianceThreshold
- Standardizes features (Z-score normalization)
- Applies PCA to reduce dimensionality (~50 components)
- Reports explained variance
- Saves preprocessed features and labels

**Run**:
```bash
python scripts/step2_preprocess.py
```

**Outputs**:
- `data/preprocessed_features.csv` (PCA components)
- `data/preprocessed_labels.csv` (binary labels)

**Key Parameters**:
- Variance threshold: 0.01 (removes near-constant genes)
- PCA components: 50 (captures major expression patterns)

---

### Step 3: Train Models
**Script**: `scripts/step3_train.py`

- Splits data into train (80%) and test (20%) sets
- Trains two ML models:
  - **Random Forest**: 100 trees, max_depth=10
  - **SVM (RBF kernel)**: C=1.0, gamma='scale'
- Uses balanced class weights to handle imbalance
- Reports training and test accuracy
- Saves trained models as pickle files

**Run**:
```bash
python scripts/step3_train.py
```

**Outputs**:
- `results/random_forest_model.pkl`
- `results/svm_model.pkl`
- `data/test_data.pkl`

---

### Step 4: Evaluate Models
**Script**: `scripts/step4_evaluate.py`

- Loads trained models and test data
- Generates predictions on test set
- Calculates comprehensive metrics:
  - Accuracy, Precision, Recall, F1-Score
  - Specificity (True Negative Rate)
  - Confusion matrices
- Displays classification reports
- Saves results to `results/accuracy.txt`

**Run**:
```bash
python scripts/step4_evaluate.py
```

**Output**: `results/accuracy.txt` (detailed evaluation metrics)

---

### Step 5: Feature Importance Analysis
**Script**: `scripts/step5_interpret.py`

- Extracts feature importance from Random Forest
- Identifies top PCA components for classification
- Creates visualizations:
  - Bar plot of top 20 components
  - Line plot of all components
- Provides biological interpretation
- Saves plots and importance data

**Run**:
```bash
python scripts/step5_interpret.py
```

**Outputs**:
- `results/feature_importance.png` (top features)
- `results/feature_importance_all.png` (all features)
- `results/feature_importance.csv` (importance data)

---

## 🧬 Biological Interpretation

### Understanding PCA Components

Principal Component Analysis (PCA) transforms high-dimensional gene expression data into a smaller set of components that capture the most variation. Each component is a linear combination of all genes:

- **PC1**: Captures the largest source of variation (often tumor vs normal distinction)
- **PC2**: Second most important variation (orthogonal to PC1)
- **PC3-PC50**: Additional patterns of expression variation

### Feature Importance in Tumor Classification

The Random Forest feature importance indicates which PCA components are most critical for distinguishing tumors from normal tissue. High-importance components likely capture:

1. **Tumor-Specific Pathways**:
   - Cell cycle dysregulation
   - Apoptosis evasion
   - DNA repair defects

2. **Tumor Microenvironment Signatures**:
   - Immune cell infiltration (T cells, B cells, macrophages)
   - Stromal activation (fibroblasts, ECM remodeling)
   - Angiogenesis markers

3. **Metabolic Reprogramming**:
   - Warburg effect (aerobic glycolysis)
   - Nutrient acquisition pathways

4. **Oncogenic Signatures**:
   - Oncogene activation
   - Tumor suppressor inactivation

### Clinical Relevance

- **Biomarker Discovery**: Important components may serve as diagnostic biomarkers
- **Molecular Subtyping**: Components can identify distinct tumor subtypes
- **Prognostic Value**: Expression patterns may predict patient outcomes
- **Therapeutic Targets**: Identified pathways may be druggable targets

---

## 📈 Expected Results

### Model Performance

Typical performance on TCGA data:
- **Accuracy**: 85-95% (depending on cancer type and data quality)
- **Precision**: High (few false positives)
- **Recall**: High (few false negatives)

### Feature Importance

- Top 5-10 PCA components typically account for 60-80% of classification importance
- PC1 often captures the primary tumor vs normal distinction
- Subsequent components may represent subtypes or microenvironment features

---

## 🔍 Tumor Microenvironment Analysis

### What is Tumor Microenvironment?

The tumor microenvironment (TME) consists of:
- **Tumor cells**: The cancer cells themselves
- **Immune cells**: Various immune cell types with anti- or pro-tumor functions
- **Stromal cells**: Fibroblasts, endothelial cells, pericytes
- **Extracellular matrix**: Structural proteins and signaling molecules

### How RNA-Seq Captures TME

RNA-Seq from bulk tumor samples measures expression from all cell types present:
- High expression of immune genes → immune cell infiltration
- High expression of stromal genes → stromal activation
- Tumor cell signatures → oncogenic pathways

### ML Models Learn TME Patterns

The trained models learn to recognize:
- **Immune-rich tumors**: High expression of immune cell markers
- **Stromal-rich tumors**: High expression of fibroblast/ECM genes
- **Immune-cold tumors**: Low immune infiltration
- **Normal tissue**: Balanced expression of all cell types

### Biological Insights

By analyzing which PCA components are most important, we can infer:
1. **Immune infiltration status**: Important components may reflect immune cell presence
2. **Stromal activation**: Components may capture fibroblast activation
3. **Tumor cell intrinsic features**: Core oncogenic pathways
4. **Heterogeneity**: Multiple important components suggest molecular subtypes

---

## 🛠️ Customization

### Adjusting Parameters

**Step 2 (Preprocessing)**:
- `variance_threshold`: Change in `step2_preprocess.py` (default: 0.01)
- `n_components`: Change PCA components (default: 50)

**Step 3 (Training)**:
- Random Forest: Modify `n_estimators`, `max_depth` in `step3_train.py`
- SVM: Modify `C`, `gamma` in `step3_train.py`
- Train/test split: Modify `test_size` (default: 0.2)

### Adding More Models

To add additional models in `step3_train.py`:
1. Import the classifier (e.g., `from sklearn.linear_model import LogisticRegression`)
2. Create and train the model
3. Save it as a pickle file
4. Add evaluation in `step4_evaluate.py`

---

## 📝 Output Files Explained

### Models
- `random_forest_model.pkl`: Trained Random Forest classifier
- `svm_model.pkl`: Trained SVM classifier

### Results
- `accuracy.txt`: Detailed evaluation metrics and confusion matrices
- `feature_importance.png`: Visualization of top 20 important features
- `feature_importance_all.png`: All features ranked by importance
- `feature_importance.csv`: Feature importance scores in tabular format

### Intermediate Data
- `merged_data.csv`: Combined expression and label data
- `preprocessed_features.csv`: PCA-transformed features
- `preprocessed_labels.csv`: Binary labels
- `test_data.pkl`: Train/test split data

---

## 🐛 Troubleshooting

### Common Issues

1. **File not found errors**:
   - Ensure you run scripts in order (step1 → step2 → step3 → step4 → step5)
   - Check that data files exist in `data/` directory

2. **Memory errors**:
   - Reduce number of PCA components in `step2_preprocess.py`
   - Use fewer Random Forest trees in `step3_train.py`

3. **Poor model performance**:
   - Check class balance (should have both tumor and normal samples)
   - Verify data quality (no excessive missing values)
   - Try adjusting hyperparameters

4. **Path errors on Windows**:
   - Scripts use `pathlib.Path` for cross-platform compatibility
   - If issues persist, check that paths use backslashes on Windows

---

## 📚 References and Further Reading

### Key Concepts
- **RNA-Sequencing**: Technology for measuring gene expression
- **PCA**: Dimensionality reduction technique
- **Random Forest**: Ensemble learning method
- **SVM**: Support Vector Machine for classification
- **Tumor Microenvironment**: Cellular and molecular environment around tumors

### TCGA Data
- The Cancer Genome Atlas: https://www.cancer.gov/tcga
- TCGA Pan-Cancer Atlas: Comprehensive multi-cancer analysis

### Machine Learning in Bioinformatics
- Scikit-learn documentation: https://scikit-learn.org/
- Applied machine learning for genomics

---

## 👥 Author and Acknowledgments

**Project**: Cancer RNA-Seq Classification Pipeline  
**Focus**: Tumor Microenvironment Analysis using Machine Learning  
**Target Audience**: Beginners in ML and bioinformatics

### Educational Purpose

This project demonstrates:
- End-to-end ML pipeline development
- Integration of ML with biological data
- Interpretation of ML results in biological context
- Best practices for reproducible research

---

## 📄 License

This project is provided for educational and research purposes.

---

## 🎓 Learning Outcomes

After completing this project, you will understand:

1. **Data Preprocessing**: How to handle high-dimensional biological data
2. **Dimensionality Reduction**: Why and how to use PCA
3. **Model Training**: How to train and compare ML models
4. **Model Evaluation**: How to assess classification performance
5. **Biological Interpretation**: How to connect ML results to biology
6. **Tumor Microenvironment**: How RNA-Seq captures TME signatures

---

## 🔄 Next Steps

Potential extensions:
1. **Gene-level analysis**: Map PCA components back to individual genes
2. **Multi-class classification**: Classify by cancer type or stage
3. **Survival analysis**: Predict patient outcomes
4. **Deep learning**: Use neural networks for classification
5. **Single-cell integration**: Analyze single-cell RNA-Seq data
6. **Pathway analysis**: Identify enriched biological pathways

---

## ✅ Checklist for Running the Pipeline

- [ ] Install required packages (`pandas`, `numpy`, `scikit-learn`, `matplotlib`)
- [ ] Place `data.csv` in `data/` directory
- [ ] Place `labels.csv` in `data/` directory
- [ ] Run `step1_load_data.py`
- [ ] Run `step2_preprocess.py`
- [ ] Run `step3_train.py`
- [ ] Run `step4_evaluate.py`
- [ ] Run `step5_interpret.py`
- [ ] Review results in `results/` directory
- [ ] Read `results/accuracy.txt` for model performance
- [ ] View `results/feature_importance.png` for biological insights

---

**Happy Learning! 🧬🤖**

