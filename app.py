from flask import Flask, render_template, request
import joblib
import numpy as np

# create flask app
app = Flask(__name__)

# load trained model
model = joblib.load("fraud_model.pkl")

# home page
@app.route("/")
def home():
    return render_template("index.html")

# prediction
@app.route("/predict", methods=["POST"])
def predict():

    amount = float(request.form["amount"])
    location = float(request.form["location"])
    device = float(request.form["device"])
    time = float(request.form["time"])

    data = np.array([[amount, location, device, time]])

    prediction = model.predict(data)

    if prediction[0] == 1:
        result = "⚠ Fraud Transaction"
    else:
        result = "✅ Safe Transaction"

    return render_template("index.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)