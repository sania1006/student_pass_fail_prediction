import joblib
from sklearn.linear_model import LogisticRegression

# Example training data
X = [[30, 80], [25, 40], [35, 90], [20, 30]]  # features
y = [1, 0, 1, 0]  # labels (1 = pass, 0 = fail)

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "pass_fail_model.pkl")

# Confirmation message
print("✅ Model trained and saved as pass_fail_model.pkl")