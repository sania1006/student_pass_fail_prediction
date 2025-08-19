import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1) Load data
df = pd.read_csv("students.csv")
print("Sample data:\n", df.head(), "\n")

# 2) Features/target
X = df[["hours_studied", "attendance"]]
y = df["pass"]

# 3) Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4) Train model
model = LogisticRegression(solver="liblinear", random_state=42)
model.fit(X_train, y_train)

# 5) Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred, digits=3))

# 6) Try interactive prediction
try:
    hrs = float(input("\nEnter hours studied (e.g., 4.5): "))
    att = float(input("Enter attendance % (e.g., 72): "))
    proba = model.predict_proba([[hrs, att]])[0,1]
    pred = int(proba >= 0.5)
    print(f"Prediction: {'Pass' if pred==1 else 'Fail'} (probability of Pass = {proba:.2f})")
except Exception as e:
    print("Input error:", e)