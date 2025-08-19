from flask import Flask, render_template, request
import joblib

# Load trained model
model = joblib.load("pass_fail_model.pkl")

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    hours = float(request.form["hours"])
    attendance = float(request.form["attendance"])

    # Get prediction and probability
    prediction = model.predict([[hours, attendance]])[0]
    probability = model.predict_proba([[hours, attendance]])[0][1] * 100  # probability of passing

    result = "Pass ✅" if prediction == 1 else "Fail ❌"
    return render_template("index.html", prediction=result, probability=round(probability, 2))

if __name__ == "__main__":
    app.run(debug=True)