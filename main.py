from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Model ko load kar rahe hain (Train nahi kar rahe)
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Form se input le rahe hain
    income = float(request.form["income"])
    loan = float(request.form["loan"])
    credit_score = float(request.form["credit"])

    # Model se prediction karwa rahe hain
    features = np.array([[income, loan, credit_score]])
    prediction = model.predict(features)

    # Result tayar kar rahe hain
    if prediction[0] == 1:
        result = "Loan Approved "
    else:
        result = "Loan Rejected "

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    # Ye line server chalati hai aur link generate karti hai
    app.run(debug=True)