# Breast Cancer Classification Using Machine Learning

## Project overview
This project compares three supervised-learning models for classifying breast cancer diagnostic measurements:
1. Artificial Neural Network (ANN)
2. Random Forest
3. Support Vector Machine (SVM)

The project uses the Wisconsin Breast Cancer Diagnostic dataset available through `sklearn.datasets.load_breast_cancer()`.

**Educational-use disclaimer:** This project is for academic purposes only. It is not a medical device and must not be used to diagnose, screen, or guide treatment for any person.

## Dataset
- 569 samples and 30 numeric features.
- Binary target from scikit-learn: `0 = malignant`, `1 = benign`.
- Expected class counts: 212 malignant and 357 benign.
- The dataset is loaded directly from scikit-learn; no separate CSV download is required.

## Workflow
- Data inspection: shape, data types, missing values, duplicate rows, summary statistics.
- Outlier inspection using the IQR rule. Outliers are flagged and visualized, not automatically deleted.
- EDA: class distribution, feature distributions, diagnosis-wise boxplots, and correlation heatmap.
- Stratified split: 70% training, 15% validation, 15% test.
- Standardization: fit on training data only. SVM uses a scikit-learn Pipeline so scaling is refitted inside each cross-validation fold. Random Forest uses original unscaled features.
- Models: neural network, random forest, and RBF-kernel SVM.
- Tuning: early stopping/dropout comparison for the neural network; GridSearchCV for Random Forest and SVM.
- Evaluation: validation comparison, then final test-set metrics, confusion matrices, ROC curves, and model comparison chart.

## Run in Google Colab
1. Upload `notebooks/Breast_Cancer_ML_Project.ipynb` to Google Colab.
2. Select Runtime → Run all.
3. Wait for training and tuning to finish.
4. The notebook writes figures, results, and trained models under `/content/breast_cancer_ml_project/`.
5. At the end, download `/content/breast_cancer_ml_outputs.zip` from the Colab Files panel or use the download code printed by the notebook.

## Repository structure
```text
breast-cancer-ml-project/
├── notebooks/
│   └── Breast_Cancer_ML_Project.ipynb
├── figures/                  # Add generated PNG figures here after running
├── results/                  # Add generated CSV/JSON/TXT results here
├── models/                   # Optional trained model exports
├── report/
│   └── Final_Report.md
├── README.md
├── requirements.txt
└── .gitignore
```

## Metrics
The notebook reports accuracy, macro precision, malignant-class recall, macro F1-score, and ROC-AUC (with benign as the positive score class). In a medical screening context, malignant recall/sensitivity is especially important, but all metrics and the confusion matrix should be interpreted together.

## Reproducibility
The notebook uses `random_state=42` and fixed NumPy/TensorFlow seeds. Some variation can still occur across hardware, TensorFlow versions, and execution environments.

## Authors
- Student: [Your full name]
- Course/section: [Course name and section]
- Instructor: [Instructor name]
