from flask import Flask, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load model and scaler
with open("classification_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler_model.pkl", "rb") as f:
    scaler = pickle.load(f)


@app.route("/")
def home():
    return "Rain Prediction API Running"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        input_data = np.array([[
            data["tempmax"],
            data["tempmin"],
            data["humidity"],
            data["snow"],
            data["snowdepth"],
            data["windgust"],
            data["windspeed"],
            data["winddir"],
            data["sealevelpressure"],
            data["cloudcover"],
            data["visibility"]
        ]])

        # scale input
        input_scaled = scaler.transform(input_data)

        # prediction
        prediction = model.predict(input_scaled)

        return jsonify({
            "rain_prediction": int(prediction[0])
        })

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)