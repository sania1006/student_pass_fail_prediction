import joblib
from sklearn.linear_model import LogisticRegression
import numpy as np

# Sample training data
X = np.array([[35, 90], [10, 30], [25, 70], [5, 20], [40, 95]])
y = np.array([1, 0, 1, 0, 1])

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "pass_fail_model.pkl")
print("✅ Model trained and saved as pass_fail_model.pkl")