
import os
from flask import Flask, request, jsonify
from flask_cors import CORS

from src.pipeline.predict_pipeline import CustomData, PredictPipeline

application = Flask(__name__)
app = application

# Allow requests from the Vercel frontend
CORS(app)

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Student Performance Predictor API is running!"
    })

@app.route("/api/predict", methods=["POST"])
def predict_datapoint():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No input data provided"}), 400

        required_fields = [
            "gender",
            "ethnicity",
            "parental_level_of_education",
            "lunch",
            "test_preparation_course",
            "reading_score",
            "writing_score"
        ]

        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        custom_data = CustomData(
            gender=data["gender"],
            race_ethnicity=data["ethnicity"],
            parental_level_of_education=data["parental_level_of_education"],
            lunch=data["lunch"],
            test_preparation_course=data["test_preparation_course"],
            reading_score=float(data["reading_score"]),
            writing_score=float(data["writing_score"])
        )

        pred_df = custom_data.get_data_as_data_frame()

        predict_pipeline = PredictPipeline()
        results = predict_pipeline.predict(pred_df)

        return jsonify({
            "prediction": float(results[0])
        })

    except (TypeError, ValueError):
        return jsonify({"error": "Please enter valid input values"}), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Please try again."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
