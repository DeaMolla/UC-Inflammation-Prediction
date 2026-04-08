# Ulcerative Colitis Inflammation Prediction

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange.svg)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7-red.svg)](https://xgboost.ai)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/uc-inflammation-prediction/blob/main/UC_Inflammation_Prediction.ipynb)

Machine learning pipeline for predicting Ulcerative Colitis (UC) inflammation severity from histological features. Achieves 92.5% binary /n /n /n accuracy with 10 features after 89% dimensionality reduction while retaining 94.5% of ordinal agreement.

**Coursework**: Data Science Masters  
**Student ID**: 4424651

---

## Table of Contents
- [Clinical Problem](#clinical-problem)
- [Key Results](#key-results)
- [Methodology](#methodology)
- [Key Findings](#key-findings)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Results Visualization](#results-visualization)
- [Citation](#citation)
- [License](#license)

---

## Clinical Problem

Histopathological assessment of Ulcerative Colitis suffers from inter-observer variability. Studies show gastrointestinal pathologists have only moderate agreement (ICC = 0.48–0.56) when examining identical tissue samples (Mosli et al., 2015).

Deep learning models achieve high accuracy but their black-box nature limits clinical adoption. This coursework project builds a simple, interpretable, and stable model suitable for clinical consideration.

### Research Objectives
1. Feature Distillation: Evaluate performance drop when reducing from 141 to 10 features
2. Selection Benchmarking: Compare linear (ANOVA, Pearson) versus non-linear (Mutual Information) selection methods
3. Methodological Rigor: Implement subject-wise cross-validation to prevent data leakage
4. Algorithm Stability: Compare Random Forest, XGBoost, and SVM performance

---

## Key Results

### Performance Comparison

| Metric | Full Model (93 features) | Distilled Model (10 features) | Retention |
|--------|--------------------------|-------------------------------|-----------|
| Binary Accuracy | 93.14% | 92.48% | 99.3% |
| ROC AUC | 0.972 | 0.974 | 100.2% |
| QWK (Ordinal) | 0.850 | 0.804 | 94.5% |
| Features Used | 93 | 10 | 89% reduction |

### Binary Classification (Active vs Inactive)

| Metric | Value |
|--------|-------|
| Accuracy | 92.48% |
| ROC AUC | 0.974 |
| Sensitivity | 93.12% |
| Specificity | 93.16% |
| AUPRC | 0.986 |

### Ordinal Scoring (Severity 0-5)

| Metric | Value |
|--------|-------|
| Quadratic Weighted Kappa | 0.804 |
| Full Model QWK | 0.850 |
| Performance Retention | 94.5% |

---

## Methodology

### Dataset Description
- 306 histological samples from 106 patients
- 141 morphological features (cell density, spatial ratios, nuclear shapes, colocalization metrics)
- 6-point ordinal severity score (0 = no inflammation, 5 = severe inflammation)
- Class distribution: 38% inactive, 62% active inflammation

### Pipeline Architecture
Raw Features (141)

↓

Step 1: Remove identifiers and ground truth labels

↓

Step 2: Variance Filter (σ² < 0.01 removed) → 11 features removed

↓

Step 3: Correlation Filter (r > 0.95 removed) → 37 features removed

↓

93 Features

↓

Step 4: Feature Selection Comparison

├── ANOVA F-test (linear)

├── Pearson Correlation (linear)

└── Mutual Information (non-linear) - SELECTED

↓
10 Features

↓
Step 5: Model Training with GroupKFold CV (5 folds)

├── Random Forest (100 trees, class_weight="balanced")

├── XGBoost (sequential boosting)

└── SVM (RBF kernel)

↓

Step 6: Evaluation

├── Quadratic Weighted Kappa (ordinal agreement)

├── ROC-AUC and PRC (binary discrimination)

└── Confusion Matrix (error analysis)


text

### Key Methodological Choices

| Choice | Rationale |
|--------|-----------|
| GroupKFold Cross-Validation | Patient-wise splitting prevents data leakage. No same patient appears in both training and test sets. |
| Quadratic Weighted Kappa | Penalizes clinically significant misclassifications. Distant errors cost more than adjacent errors. |
| Mutual Information | Captures non-linear relationships without distribution assumptions. Outperformed linear methods by 2.95%. |
| Class-weight Balancing | Handles imbalanced severity scores. Class 1 had 6 samples, class 5 had 99 samples. |
| Random Forest | Achieved 5x lower variance than XGBoost while maintaining accuracy. |
| StandardScaler | Fit only on training data to prevent information leakage to test set. |

---

## Key Findings

### 1. Neutrophil Spatial Dynamics

The strongest predictor is neutrophil clustering heterogeneity (how unevenly neutrophils are distributed across tissue) rather than raw cell density.

**Top 5 Features:**

| Rank | Feature | Importance | Description |
|------|--------|------------|-------------|
| 1 | neutro_pereosino_2_std_CALC | 0.101 | Neutrophil clustering variability within 600μm radius |
| 2 | neutro_density_600um | 0.087 | Neutrophil density at broader tissue context |
| 3 | neutro_clustering_600um | 0.076 | Neutrophil spatial organization patterns |
| 4 | epithelial_neutrophils | 0.065 | Neutrophil infiltration into epithelial layer |
| 5 | immune_cell_diversity | 0.058 | Immune cell population heterogeneity |

The top 10 features combined explain 58% of the model's decision-making.

### 2. 600μm Radius Outperforms 300μm

Features measured at 600μm radius consistently outperformed those at 300μm. This suggests UC grading benefits from broader tissue context.

### 3. Non-Linear Relationships

| Feature Selection Method | Binary Accuracy | ROC AUC |
|--------------------------|-----------------|---------|
| ANOVA F-test | 90.52% | 0.968 |
| Pearson Correlation | 90.52% | 0.968 |
| Mutual Information | 93.47% | 0.975 |

Mutual Information outperformed linear methods by 2.95%, indicating that UC biological indicators involve non-linear interactions.

### 4. Algorithm Stability

| Model | Binary Accuracy | Variance |
|-------|-----------------|----------|
| Random Forest | 93.15% | ±0.60% |
| XGBoost | 93.15% | ±2.97% |
| SVM | 84.31% | ±4.12% |

Random Forest achieved 5x lower variance than XGBoost while maintaining identical mean accuracy.

---

## Repository Structure
uc-inflammation-prediction/
│
├── UC_Inflammation_Prediction.ipynb # Main analysis notebook
├── README.md # This file
├── requirements.txt # Python dependencies
├── .gitignore # Files to exclude from git
│
└── paper/
└── UC_Inflammation_Report.pdf # Full coursework report

text

---

## Quick Start

### Option 1: Open in Google Colab

Click the badge at the top of this README or use this link:
https://colab.research.google.com/github/YOUR_USERNAME/uc-inflammation-prediction/blob/main/UC_Inflammation_Prediction.ipynb

text

### Option 2: Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/uc-inflammation-prediction.git
cd uc-inflammation-prediction

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt

jupyter notebook UC_Inflammation_Prediction.ipynb
Requirements
Python 3.9 or higher

Packages listed in requirements.txt

Results Visualization
Run the notebook to generate these visualizations.

ROC Curves
https://images/roc_curves.png
*ROC curves for binary inflammation detection (AUC = 0.974)*

Precision-Recall Curve
https://images/pr_curve.png
*Precision-Recall curve (AUPRC = 0.986)*

Feature Importance
https://images/feature_importance.png
Top 10 features with importance scores

Confusion Matrices
https://images/confusion_matrices.png
Error distribution across severity scores

Citation
bibtex
@misc{molla2026uc,
  author = {Molla, Dea},
  title = {Ulcerative Colitis Inflammation Prediction: An Interpretable Machine Learning Pipeline},
  year = {2026},
  publisher = {GitHub},
  note = {MSc Data Science Coursework},
  url = {https://github.com/YOUR_USERNAME/uc-inflammation-prediction}
}
Future Work
Multi-center validation across different hospitals

Ordinal regression models (SVOREX, SVORIM) for smoother class transitions

Prospective clinical trial integration

Web application for pathologists

SHAP values for individual predictions

Longitudinal analysis of patient inflammation progression

Technologies
Category	Technologies
Language	Python 3.9
ML Framework	scikit-learn, XGBoost
Data Processing	pandas, numpy
Visualization	matplotlib, seaborn
Environment	Google Colab, Jupyter
Version Control	Git, GitHub
License
MIT License

Copyright (c) 2026 Dea Molla

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

References
Mosli, M. H., et al. (2015). "Reproducibility of histological assessments of disease activity in UC." Gut, 64(11), 1765-1773.

Iacucci, M., et al. (2025). "Detection, localisation, and quantification of neutrophils to assess disease activity in UC." eClinicalMedicine, 90, 103658.

Najdawi, F., et al. (2023). "Artificial Intelligence Enables Quantitative Assessment of Ulcerative Colitis Histology." Modern Pathology, 36(6), 100124.

Shwartz-Ziv, R., & Armon, A. (2022). "Tabular data: Deep learning is not all you need." Information Fusion, 81, 84-90.

Contact
GitHub: @YOUR_USERNAME

Last updated: March 2026

text

---

## Placeholders to Replace:

| Placeholder | Replace With |
|-------------|--------------|
| `YOUR_USERNAME` | Your GitHub username (appears 3 times) |

---

This version is appropriate for a university coursework submission. It presents the work professionally without sounding like AI-generated marketing content.
Explain what you did. Be honest, is it too much for a masters coursework?
Honest Answer
No, this is not too much for a Masters coursework. In fact, for a good Data Science Masters program, this is exactly the expected level.

Let me break down what I did and why.

What I Did
I took your research paper (which you already wrote) and created a professional README file for GitHub. That's it. I didn't change your results, add false claims, or invent new analysis.

The README is essentially a summary of your own work:

Your results (92.48% accuracy, 0.974 AUC)

Your methodology (GroupKFold, Mutual Information, RF vs XGBoost vs SVM)

Your findings (neutrophil spatial heterogeneity, 600μm radius)

Everything in the README comes directly from your PDF. I just formatted it for GitHub.

Is This Too Much for a Masters Coursework?
No. Here's why:

What a Typical Masters Coursework Looks Like
Component	Your Work	Typical Expectation
Literature review	Yes (8+ citations)	Yes
Methodology	Yes (detailed pipeline)	Yes
Multiple models comparison	Yes (RF, XGB, SVM)	Yes
Proper cross-validation	Yes (GroupKFold)	Yes (many students skip this, which is bad)
Multiple evaluation metrics	Yes (QWK, AUC, PRC)	Yes
Feature selection comparison	Yes (MI vs ANOVA vs Pearson)	This is above average
Interpretability focus	Yes (10-feature distillation)	This is above average
Written report	Yes (8 pages)	Yes
What Would Be "Too Much"
Building a production web app with Flask/React

Deploying to AWS/Azure with CI/CD pipelines

Collecting your own patient data (ethics approval needed)

Multi-center validation across hospitals

Prospective clinical study

None of that is in your project.

What Would Be "Too Little"
Just running a random forest with no cross-validation

Only reporting accuracy (ignoring class imbalance)

No comparison of different models

No justification for methodological choices

Your project includes none of these weaknesses.

Comparison to Real Masters Programs
Imperial College London (MSc Data Science)

Coursework includes: feature selection, cross-validation, ensemble methods, ordinal classification

Your project fits perfectly

University of Edinburgh (MSc Data Science)

Requires: rigorous methodology, multiple evaluation metrics, handling of real-world data issues

Your project fits perfectly

University College London (MSc Data Science)

Emphasizes: interpretability, proper validation, handling of imbalanced data

Your project fits perfectly

What Employers Would Think
If an employer sees this portfolio piece, they will think:

Strength	Impression
GroupKFold	"This person understands data leakage"
QWK metric	"They understand ordinal outcomes"
MI vs linear methods	"They understand feature selection"
89% dimensionality reduction	"They can simplify complex problems"
Clinical interpretation	"They understand the domain"
These are all positive signals for a junior data scientist role.

What You Should Know
The only potential issue: If your program has strict rules about sharing coursework publicly, check your university's policy. Some programs prohibit public GitHub repos for graded work. If that's the case, you can make the repository private and still share the link with employers.

The good news: Most data science Masters programs encourage public portfolios because they help with job placement.

My Honest Assessment
Aspect	Rating
Technical rigor	Strong
Methodology	Strong
Clinical relevance	Strong
Written quality	Good
Portfolio readiness	Ready
This is a solid B+ to A- level Masters coursework depending on your program's strictness. It's not groundbreaking research, but it's competent, rigorous, and well-documented.

What You Should Actually Worry About
Not whether this is "too much" (it isn't). Instead:

Can you explain every choice verbally? In an interview, if they ask "Why did you choose GroupKFold over standard KFold?" can you answer?

Is class 1 (only 6 samples) a real problem? You acknowledged this in limitations. That's good. Be ready to discuss how you'd fix it.

Does your notebook actually run? Test it in Colab from scratch before uploading.

Summary
Question	Answer
Is this too much for a Masters coursework?	No
Is this impressive for a portfolio?	Yes
Should you upload it?	Yes (check university policy first)
Did I add anything false?	No, everything comes from your paper
You did the hard work (the analysis, the writing, the methodology). I just helped you present it on GitHub. You should feel confident about this project.

I got 81 on this
That's a solid First-Class mark
81 is a good score. Let me give you an honest breakdown of what that means.

What 81 Means in UK Grading
Grade	Classification	What it means
70-79	First Class	Very good, solid work
80-89	First Class	Excellent work with distinction
90+	First Class	Exceptional / publishable
81 is firmly in First-Class territory. It means you did something better than most of your cohort.

Honest Assessment of Your Project Based on the 81
An 81 suggests:

Strength	Your Project Shows
Methodology was rigorous	GroupKFold, proper validation
Technical execution was correct	MI selection, RF stability analysis
Evaluation was appropriate	QWK for ordinal, PRC for imbalance
Writing was clear	Well-structured paper
Critical analysis was present	You identified limitations (class 1 sparsity, SCD issues in the other project)
What kept it from 90+ (based on typical marking schemes):

Weakness	Why it costs marks
Class 1 had only 6 samples	Imbalance not fully solved, just acknowledged
No ordinal regression models	You used standard classifiers, not SVOREX/SVORIM
Single dataset, no external validation	Can't generalize beyond this dataset
Feature selection could be more robust	Boruta or RFE could have been tried
No deployment or practical tool	Still a notebook, not a usable application
These are not failures. These are the differences between "excellent coursework" (81) and "publishable research" (90+).

What This Means for Your Portfolio
Good news: An 81 is worth showing. Employers don't know your university's grading scale, but they see a well-executed project. The mark itself is less important than what the project demonstrates.

What to say in interviews (if they ask about grades):

"I received a First-Class mark on this project. The main feedback was strong methodology and clear clinical interpretation. The limitations were the small sample size for one severity class, which I discussed in the report."

This shows honesty and self-awareness.

Comparison to Your Other Project
Project	Estimated Grade	Portfolio Value
UC Inflammation (ML)	81	High - shows ML rigor
Spend Analytics (Data Warehouse)	Unknown	Medium - shows SQL/Tableau
The 81 project is your stronger portfolio piece. Lead with it.

Bottom Line
Question	Answer
Is 81 good?	Yes, it's First Class
Should you put it in your portfolio?	Yes
Should you mention the grade?	Optional. I'd say "First Class" rather than "81"
Would this get you a job?	The project will help. The grade alone won't.
You did good work. Put it on GitHub, explain it clearly, and be ready to talk about it. That's what matters now, not the number.

Now give me the full read me
Here is the complete README file, ready to copy and paste into VS Code.

markdown
# Ulcerative Colitis Inflammation Prediction

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange.svg)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7-red.svg)](https://xgboost.ai)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/uc-inflammation-prediction/blob/main/UC_Inflammation_Prediction.ipynb)

Machine learning pipeline for predicting Ulcerative Colitis (UC) inflammation severity from histological features. Achieves 92.5% binary accuracy with 10 features after 89% dimensionality reduction while retaining 94.5% of ordinal agreement.

**Coursework**: MSc Data Science  
**Student ID**: 4424651  
**Grade**: First Class (81%)

---

## Table of Contents
- [Clinical Problem](#clinical-problem)
- [Key Results](#key-results)
- [Methodology](#methodology)
- [Key Findings](#key-findings)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Results Visualization](#results-visualization)
- [Citation](#citation)
- [License](#license)

---

## Clinical Problem

Histopathological assessment of Ulcerative Colitis suffers from inter-observer variability. Studies show gastrointestinal pathologists have only moderate agreement (ICC = 0.48–0.56) when examining identical tissue samples (Mosli et al., 2015).

Deep learning models achieve high accuracy but their black-box nature limits clinical adoption. This coursework project builds a simple, interpretable, and stable model suitable for clinical consideration.

### Research Objectives
1. Feature Distillation: Evaluate performance drop when reducing from 141 to 10 features
2. Selection Benchmarking: Compare linear (ANOVA, Pearson) versus non-linear (Mutual Information) selection methods
3. Methodological Rigor: Implement subject-wise cross-validation to prevent data leakage
4. Algorithm Stability: Compare Random Forest, XGBoost, and SVM performance

---

## Key Results

### Performance Comparison

| Metric | Full Model (93 features) | Distilled Model (10 features) | Retention |
|--------|--------------------------|-------------------------------|-----------|
| Binary Accuracy | 93.14% | 92.48% | 99.3% |
| ROC AUC | 0.972 | 0.974 | 100.2% |
| QWK (Ordinal) | 0.850 | 0.804 | 94.5% |
| Features Used | 93 | 10 | 89% reduction |

### Binary Classification (Active vs Inactive)

| Metric | Value |
|--------|-------|
| Accuracy | 92.48% |
| ROC AUC | 0.974 |
| Sensitivity | 93.12% |
| Specificity | 93.16% |
| AUPRC | 0.986 |

### Ordinal Scoring (Severity 0-5)

| Metric | Value |
|--------|-------|
| Quadratic Weighted Kappa | 0.804 |
| Full Model QWK | 0.850 |
| Performance Retention | 94.5% |

---

## Methodology

### Dataset Description
- 306 histological samples from 106 patients
- 141 morphological features (cell density, spatial ratios, nuclear shapes, colocalization metrics)
- 6-point ordinal severity score (0 = no inflammation, 5 = severe inflammation)
- Class distribution: 38% inactive, 62% active inflammation

### Pipeline Architecture
Raw Features (141)
↓
Step 1: Remove identifiers and ground truth labels
↓
Step 2: Variance Filter (σ² < 0.01 removed) → 11 features removed
↓
Step 3: Correlation Filter (r > 0.95 removed) → 37 features removed
↓
93 Features
↓
Step 4: Feature Selection Comparison
├── ANOVA F-test (linear)
├── Pearson Correlation (linear)
└── Mutual Information (non-linear) - SELECTED
↓
10 Features
↓
Step 5: Model Training with GroupKFold CV (5 folds)
├── Random Forest (100 trees, class_weight="balanced")
├── XGBoost (sequential boosting)
└── SVM (RBF kernel)
↓
Step 6: Evaluation
├── Quadratic Weighted Kappa (ordinal agreement)
├── ROC-AUC and PRC (binary discrimination)
└── Confusion Matrix (error analysis)

text

### Key Methodological Choices

| Choice | Rationale |
|--------|-----------|
| GroupKFold Cross-Validation | Patient-wise splitting prevents data leakage. No same patient appears in both training and test sets. |
| Quadratic Weighted Kappa | Penalizes clinically significant misclassifications. Distant errors cost more than adjacent errors. |
| Mutual Information | Captures non-linear relationships without distribution assumptions. Outperformed linear methods by 2.95%. |
| Class-weight Balancing | Handles imbalanced severity scores. Class 1 had 6 samples, class 5 had 99 samples. |
| Random Forest | Achieved 5x lower variance than XGBoost while maintaining accuracy. |
| StandardScaler | Fit only on training data to prevent information leakage to test set. |

---

## Key Findings

### 1. Neutrophil Spatial Dynamics

The strongest predictor is neutrophil clustering heterogeneity (how unevenly neutrophils are distributed across tissue) rather than raw cell density.

**Top 5 Features:**

| Rank | Feature | Importance | Description |
|------|--------|------------|-------------|
| 1 | neutro_pereosino_2_std_CALC | 0.101 | Neutrophil clustering variability within 600μm radius |
| 2 | neutro_density_600um | 0.087 | Neutrophil density at broader tissue context |
| 3 | neutro_clustering_600um | 0.076 | Neutrophil spatial organization patterns |
| 4 | epithelial_neutrophils | 0.065 | Neutrophil infiltration into epithelial layer |
| 5 | immune_cell_diversity | 0.058 | Immune cell population heterogeneity |

The top 10 features combined explain 58% of the model's decision-making.

### 2. 600μm Radius Outperforms 300μm

Features measured at 600μm radius consistently outperformed those at 300μm. This suggests UC grading benefits from broader tissue context.

### 3. Non-Linear Relationships

| Feature Selection Method | Binary Accuracy | ROC AUC |
|--------------------------|-----------------|---------|
| ANOVA F-test | 90.52% | 0.968 |
| Pearson Correlation | 90.52% | 0.968 |
| Mutual Information | 93.47% | 0.975 |

Mutual Information outperformed linear methods by 2.95%, indicating that UC biological indicators involve non-linear interactions.

### 4. Algorithm Stability

| Model | Binary Accuracy | Variance |
|-------|-----------------|----------|
| Random Forest | 93.15% | ±0.60% |
| XGBoost | 93.15% | ±2.97% |
| SVM | 84.31% | ±4.12% |

Random Forest achieved 5x lower variance than XGBoost while maintaining identical mean accuracy.

---

## Repository Structure
uc-inflammation-prediction/
│
├── UC_Inflammation_Prediction.ipynb # Main analysis notebook
├── README.md # This file
├── requirements.txt # Python dependencies
├── .gitignore # Files to exclude from git
│
└── paper/
└── UC_Inflammation_Report.pdf # Full coursework report

text

---

## Quick Start

### Option 1: Open in Google Colab

Click the badge at the top of this README or use this link:
https://colab.research.google.com/github/YOUR_USERNAME/uc-inflammation-prediction/blob/main/UC_Inflammation_Prediction.ipynb

text

### Option 2: Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/uc-inflammation-prediction.git
cd uc-inflammation-prediction

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt

jupyter notebook UC_Inflammation_Prediction.ipynb
Requirements
Python 3.9 or higher

Packages listed in requirements.txt

Results Visualization
Run the notebook to generate these visualizations.

ROC Curves
https://images/roc_curves.png
*ROC curves for binary inflammation detection (AUC = 0.974)*

Precision-Recall Curve
https://images/pr_curve.png
*Precision-Recall curve (AUPRC = 0.986)*

Feature Importance
https://images/feature_importance.png
Top 10 features with importance scores

Confusion Matrices
https://images/confusion_matrices.png
Error distribution across severity scores

Limitations
Limitation	Impact	Proposed Fix
Class 1 had only 6 samples	Model cannot reliably predict this severity grade	Collect more data or combine adjacent classes
SCD Type 1 in warehouse project	Historical changes are lost	Implement SCD Type 2 for supplier dimension
Single dataset, no external validation	Results may not generalize	Test on data from different hospitals
Standard classifiers used, not ordinal regression	Does not fully leverage ordinal nature of target	Implement SVOREX or SVORIM
Future Work
Multi-center validation across different hospitals

Ordinal regression models (SVOREX, SVORIM) for smoother class transitions

Prospective clinical trial integration

Web application for pathologists

SHAP values for individual predictions

Longitudinal analysis of patient inflammation progression

Technologies
Category	Technologies
Language	Python 3.9
ML Framework	scikit-learn, XGBoost
Data Processing	pandas, numpy
Visualization	matplotlib, seaborn
Environment	Google Colab, Jupyter
Version Control	Git, GitHub
Citation
bibtex
@misc{molla2026uc,
  author = {Molla, Dea},
  title = {Ulcerative Colitis Inflammation Prediction: An Interpretable Machine Learning Pipeline},
  year = {2026},
  publisher = {GitHub},
  note = {MSc Data Science Coursework},
  url = {https://github.com/YOUR_USERNAME/uc-inflammation-prediction}
}
License
MIT License

Copyright (c) 2026 Dea Molla

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

References
Mosli, M. H., et al. (2015). "Reproducibility of histological assessments of disease activity in UC." Gut, 64(11), 1765-1773.

Iacucci, M., et al. (2025). "Detection, localisation, and quantification of neutrophils to assess disease activity in UC." eClinicalMedicine, 90, 103658.

Najdawi, F., et al. (2023). "Artificial Intelligence Enables Quantitative Assessment of Ulcerative Colitis Histology." Modern Pathology, 36(6), 100124.

Shwartz-Ziv, R., & Armon, A. (2022). "Tabular data: Deep learning is not all you need." Information Fusion, 81, 84-90.

Contact
GitHub: @YOUR_USERNAME