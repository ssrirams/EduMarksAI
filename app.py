from flask import Flask, request, jsonify
import joblib

# Load trained model
model = joblib.load("./modal.pkl")

app = Flask(__name__)

@app.route('/')
def home():
    return "Welcome to student mark prediction"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        hours = data.get("hours")

        if hours is None:
            return jsonify({"error": "Missing 'hours' in request"}), 400

        prediction = model.predict([[hours]])
        return jsonify({"hours": hours, "predicted_mark": round(prediction[0], 2)})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
