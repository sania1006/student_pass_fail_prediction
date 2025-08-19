import joblib

# Load the trained model
model = joblib.load("pass_fail_model.pkl")

# Example student data [study_hours, attendance]
new_student = [[28, 75]]

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("✅ The student is predicted to PASS")
else:
    print("❌ The student is predicted to FAIL")