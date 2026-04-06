# Binary Logistic Regression - Student Pass/Fail Prediction

A machine learning project that predicts whether a university student will **Pass or Fail** a programming course using Binary Logistic Regression.

---

## Problem Statement

A university wants to identify at-risk students early so they can receive academic support before it is too late. This model uses academic and behavioral features to predict student outcomes.

---

## Dataset

**File:** `Binary_Logistic_Regression_Student_Dataset_160.xlsx`  
**Records:** 160 students  
**Target:** `Pass` (0 = Fail, 1 = Pass)

| Feature | Description |
|---|---|
| Study_Hours | Average study hours per day |
| Attendance | Attendance percentage (0-100) |
| Assignment | Assignment average (out of 10) |
| Mid | Mid exam marks (out of 30) |
| Lab | Lab performance score (out of 10) |
| Pass | Target variable (0 = Fail, 1 = Pass) |

---

## Project Structure

```
.
├── binary_logistic_regression_lab.py   # Main script
├── Binary_Logistic_Regression_Student_Dataset_160.xlsx  # Dataset
└── README.md
```

---

## Requirements

```
pandas
numpy
scikit-learn
openpyxl
```

Install all dependencies with:

```bash
pip install pandas numpy scikit-learn openpyxl
```

---

## How to Run

### Option 1: Using a Virtual Environment (Recommended)

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
pip install pandas numpy scikit-learn openpyxl
python binary_logistic_regression_lab.py
```

**Mac / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn openpyxl
python binary_logistic_regression_lab.py
```

To deactivate the virtual environment when done:
```bash
deactivate
```

### Option 2: Without Virtual Environment

1. Clone the repository and navigate into it
2. Place the dataset file in the same directory as the script
3. Run the script:

```bash
python binary_logistic_regression_lab.py
```

---

## What the Script Covers

| Part | Description |
|---|---|
| Part 1 | Load and inspect the dataset |
| Part 2 | Separate features (X) and target (y) |
| Part 3 | Train-test split (80% / 20%) |
| Part 4 | Train the Logistic Regression model |
| Part 5 | Predict on test data |
| Part 6 | Evaluate using accuracy, confusion matrix, precision, recall |
| Part 7 | Predict outcomes for 3 new students |
| Part 8 | Feature importance analysis |
| Part 9 | Compare results at decision thresholds 0.5 and 0.6 |

---

## Results

| Metric | Score |
|---|---|
| Accuracy | 96.88% |
| Precision | 93.33% |
| Recall | 100.00% |

**Most influential feature:** Assignment  
**Least influential feature:** Attendance

---

## Sample Predictions

| Student | Study | Attendance | Assignment | Mid | Lab | Prediction | P(Pass) |
|---|---|---|---|---|---|---|---|
| Student 1 | 4 | 70% | 6 | 15 | 7 | FAIL | 36.21% |
| Student 2 | 2 | 55% | 4 | 10 | 5 | FAIL | ~0% |
| Student 3 | 7 | 85% | 8 | 22 | 9 | PASS | ~100% |

---

## Course

**Subject:** Artificial Intelligence Lab  
**Topic:** Binary Logistic Regression
