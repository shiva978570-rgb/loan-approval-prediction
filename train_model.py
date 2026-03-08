from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Model load kar rahe hain
try:
    model = pickle.load(open("model.pkl", "rb"))
except FileNotFoundError:
    print("Error: model.pkl nahi mila!")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Form se data le rahe hain
    income = float(request.form["income"])
    loan = float(request.form["loan"])
    credit_score = float(request.form["credit"])

    # Prediction kar rahe hain
    features = np.array([[income, loan, credit_score]])
    prediction = model.predict(features)

    # Result set kar rahe hain
    result = "Loan Approved " if prediction[0] == 1 else "Loan Rejected "

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)