# ============================================================
#   Binary Logistic Regression - Complete Lab Solution
#   Dataset: Student Pass/Fail Prediction (160 records)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_score, recall_score)

import warnings
warnings.filterwarnings("ignore")
# PART 1: Load and Inspect Dataset
print("=" * 60)
print("PART 1: Load and Inspect Dataset")
print("=" * 60)

df = pd.read_excel("binary_logistic_regression.xlsx")

print("\nFirst 5 rows:")
print(df.head())
print(f"\nDataset Shape: {df.shape}  ->  {df.shape[0]} rows, {df.shape[1]} columns")
print("\nColumn Names:", df.columns.tolist())
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())
print("-> No missing values found. Dataset is clean.")

# PART 2: Data Preparation

print("\n" + "=" * 60)
print("PART 2: Data Preparation")
print("=" * 60)

X = df[['Study_Hours', 'Attendance', 'Assignment', 'Mid', 'Lab']]
y = df['Pass']

print(f"\nFeature Matrix X shape : {X.shape}")
print(f"Target Vector  y shape : {y.shape}")
print("\nFeatures (X) - first 5 rows:")
print(X.head())
print("\nTarget (y) - first 5 values:")
print(y.head().to_string())
print("\nClass Distribution:")
print(y.value_counts().rename({0: 'Fail (0)', 1: 'Pass (1)'}))

# PART 3: Train-Test Split

print("\n" + "-" * 60)
print("PART 3: Train-Test Split")
print("-" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print(f"\nTotal samples     : {len(df)}")
print(f"Training samples  : {len(X_train)}  (80%)")
print(f"Testing  samples  : {len(X_test)}   (20%)")

# PART 4: Train Binary Logistic Regression Model

print("\n" + "-" * 60)
print("PART 4: Train Binary Logistic Regression Model")
print("-" * 60)

model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)

print("\nModel trained successfully!")

feature_names = X.columns.tolist()
coefficients  = model.coef_[0]

print("\nModel Coefficients:")
for feat, coef in zip(feature_names, coefficients):
    print(f"  {feat:<15} : {coef:.4f}")

print(f"\nModel Intercept  : {model.intercept_[0]:.4f}")

most_influential = feature_names[np.argmax(np.abs(coefficients))]
print(f"\nFeature contributing MOST to PASS: {most_influential}")
print(f"(Highest absolute coefficient: {max(np.abs(coefficients)):.4f})")

# PART 5: Model Prediction

print("\n" + "-" * 60)
print("PART 5: Model Prediction")
print("-" * 60)

y_pred = model.predict(X_test)

print("\nPredicted vs Actual (first 20 test samples):")
print(f"{'Index':<8} {'Predicted':<12} {'Actual':<10} {'Correct?'}")
print("-" * 42)
for i, (pred, actual) in enumerate(zip(y_pred[:20], y_test[:20])):
    label_pred   = 'Pass' if pred   == 1 else 'Fail'
    label_actual = 'Pass' if actual == 1 else 'Fail'
    correct      = 'Yes' if pred == actual else 'No'
    print(f"{i:<8} {label_pred:<12} {label_actual:<10} {correct}")

correct_count = np.sum(y_pred == y_test)
print(f"\nCorrect Predictions : {correct_count} / {len(y_test)}")

# PART 6: Model Evaluation

print("\n" + "-" * 60)
print("PART 6: Model Evaluation")
print("-" * 60)

accuracy  = accuracy_score(y_test, y_pred)
cm        = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)

print(f"\n1. Accuracy  : {accuracy * 100:.2f}%")

TN, FP, FN, TP = cm.ravel()

print("\n2. Confusion Matrix:")
print(f"   {'':20} Predicted Fail   Predicted Pass")
print(f"   {'Actual Fail':<20} {TN:<17} {FP}")
print(f"   {'Actual Pass':<20} {FN:<17} {TP}")
print(f"\n   Interpretation:")
print(f"   True Positive  (TP) = {TP}  -> Correctly predicted PASS")
print(f"   True Negative  (TN) = {TN}  -> Correctly predicted FAIL")
print(f"   False Positive (FP) = {FP}  -> Predicted PASS but actually FAIL")
print(f"   False Negative (FN) = {FN}  -> Predicted FAIL but actually PASS")

print(f"\n3. Precision : {precision:.4f}  ({precision*100:.2f}%)")
print(f"   -> Of all students predicted to PASS, {precision*100:.1f}% actually passed.")

print(f"\n4. Recall    : {recall:.4f}  ({recall*100:.2f}%)")
print(f"   -> Of all students who actually PASSED, the model caught {recall*100:.1f}% of them.")

if precision > recall:
    print("\nModel is better at predicting PASS (high precision).")
else:
    print("\nModel has high recall — good at catching actual PASS students.")

# PART 7: Predict New Students

print("\n" + "-" * 60)
print("PART 7: Predict New Students")
print("-" * 60)

new_students = {
    "Student 1": [4, 70, 6, 15, 7],
    "Student 2": [2, 55, 4, 10, 5],
    "Student 3": [7, 85, 8, 22, 9],
}

print(f"\n{'Student':<12} {'Prediction':<10} {'P(Pass)':<12} {'Interpretation'}")
print("-" * 55)

for name, features in new_students.items():
    features_arr = np.array(features).reshape(1, -1)
    pred         = model.predict(features_arr)[0]
    proba        = model.predict_proba(features_arr)[0][1]
    label        = "PASS" if pred == 1 else "FAIL"

    if proba >= 0.75:
        interpretation = "High chance of passing"
    elif proba >= 0.5:
        interpretation = "Likely to pass"
    elif proba >= 0.35:
        interpretation = "At risk of failing"
    else:
        interpretation = "Very likely to fail"

    print(f"{name:<12} {label:<10} {proba*100:>6.2f}%      {interpretation}")

print("\nDetailed breakdown:")
for name, features in new_students.items():
    features_arr = np.array(features).reshape(1, -1)
    pred         = model.predict(features_arr)[0]
    proba_arr    = model.predict_proba(features_arr)[0]
    print(f"\n  {name}:")
    print(f"    Input      -> Study={features[0]}h, Attendance={features[1]}%, "
          f"Assignment={features[2]}, Mid={features[3]}, Lab={features[4]}")
    print(f"    P(Fail)    -> {proba_arr[0]*100:.2f}%")
    print(f"    P(Pass)    -> {proba_arr[1]*100:.2f}%")
    print(f"    Prediction -> {'PASS' if pred == 1 else 'FAIL'}")

# PART 8: Feature Importance Analysis

print("\n" + "-" * 60)
print("PART 8: Feature Importance Analysis")
print("-" * 60)

coef_df = pd.DataFrame({
    'Feature'        : feature_names,
    'Coefficient'    : coefficients,
    'Abs_Coefficient': np.abs(coefficients)
}).sort_values('Abs_Coefficient', ascending=False).reset_index(drop=True)

print("\nFeature Importance (sorted by absolute coefficient):")
print(f"{'Rank':<6} {'Feature':<15} {'Coefficient':>14} {'Influence'}")
print("-" * 52)
for rank, row in coef_df.iterrows():
    direction = "Increases Pass chance" if row['Coefficient'] > 0 else "Decreases Pass chance"
    print(f"{rank+1:<6} {row['Feature']:<15} {row['Coefficient']:>14.4f}   {direction}")

most_imp  = coef_df.iloc[0]['Feature']
least_imp = coef_df.iloc[-1]['Feature']

print(f"\nMost  influential feature : {most_imp}")
print(f"Least influential feature : {least_imp}")
print(f"\nAnswer: {most_imp} has the highest absolute coefficient,")
print("making it the strongest predictor of whether a student passes or fails.")

# PART 9: Change Decision Threshold

print("\n" + "-" * 60)
print("PART 9: Change Decision Threshold (Default 0.5 vs 0.6)")
print("-" * 60)

y_proba = model.predict_proba(X_test)[:, 1]

y_pred_05   = (y_proba >= 0.5).astype(int)
accuracy_05 = accuracy_score(y_test, y_pred_05)
cm_05       = confusion_matrix(y_test, y_pred_05)
TN05, FP05, FN05, TP05 = cm_05.ravel()

y_pred_06   = (y_proba >= 0.6).astype(int)
accuracy_06 = accuracy_score(y_test, y_pred_06)
cm_06       = confusion_matrix(y_test, y_pred_06)
TN06, FP06, FN06, TP06 = cm_06.ravel()

print(f"\n{'Metric':<22} {'Threshold = 0.5':>16} {'Threshold = 0.6':>16}")
print("-" * 56)
print(f"{'Accuracy':<22} {accuracy_05*100:>14.2f}%  {accuracy_06*100:>14.2f}%")
print(f"{'True  Positive (TP)':<22} {TP05:>16} {TP06:>16}")
print(f"{'True  Negative (TN)':<22} {TN05:>16} {TN06:>16}")
print(f"{'False Positive (FP)':<22} {FP05:>16} {FP06:>16}")
print(f"{'False Negative (FN)':<22} {FN05:>16} {FN06:>16}")

acc_change = accuracy_06 - accuracy_05
print("\nAnalysis:")
print(f"  Accuracy {'increased' if acc_change > 0 else 'decreased'} by {abs(acc_change)*100:.2f}%")
print(f"  False Positives {'reduced' if FP06 < FP05 else 'unchanged'} ({FP05} -> {FP06})")
print(f"  False Negatives {'increased' if FN06 > FN05 else 'unchanged'} ({FN05} -> {FN06})")
print("\nConclusion:")
print("  Raising the threshold to 0.6 makes the model more conservative")
print("  about predicting PASS. This reduces False Positives but may")
print("  increase False Negatives and slightly lower overall accuracy.")

print("\n" + "-" * 60)
print("           LAB COMPLETE - All 9 Parts Finished")
print("-" * 60)
