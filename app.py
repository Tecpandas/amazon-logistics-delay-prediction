from flask import Flask, render_template, request
import pandas as pd
import joblib
import logging

# ===================================
# CONFIGURE LOGGING
# ===================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ===================================
# LOAD MODEL & PREPROCESSOR
# ===================================

model = None
preprocessor = None

try:
    model = joblib.load('model.pkl')
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")

try:
    preprocessor = joblib.load('preprocessor.pkl')
    logger.info("Preprocessor loaded successfully")
except Exception as e:
    logger.error(f"Error loading preprocessor: {e}")

# ===================================
# HOME PAGE
# ===================================

@app.route('/')
def home():
    return render_template('index.html')

# ===================================
# PREDICTION ROUTE
# ===================================

@app.route('/predict', methods=['POST'])
def predict():

    try:
        # Check if model and preprocessor are loaded
        if model is None or preprocessor is None:
            error_msg = "Error: Model or preprocessor not loaded. Please ensure model.pkl and preprocessor.pkl exist."
            logger.error(error_msg)
            return render_template(
                'result.html',
                prediction=error_msg
            ), 500

        # Get input values
        agent_age = float(request.form['Agent_Age'])
        agent_rating = float(request.form['Agent_Rating'])
        distance = float(request.form['Distance'])

        weather = request.form['Weather']
        traffic = request.form['Traffic']
        vehicle = request.form['Vehicle']
        area = request.form['Area']

        # Create dataframe
        input_data = pd.DataFrame({
            'Agent_Age': [agent_age],
            'Agent_Rating': [agent_rating],
            'Weather': [weather],
            'Traffic': [traffic],
            'Vehicle': [vehicle],
            'Area': [area],
            'Distance': [distance]
        })

        # Apply preprocessing
        input_processed = preprocessor.transform(input_data)

        # Prediction
        prediction = model.predict(input_processed)[0]

        # Probability
        prediction_proba = model.predict_proba(input_processed)[0]

        # Result
        if prediction == 1:
            result = "🔴 DELAYED DELIVERY RISK"
            confidence = prediction_proba[1] * 100
        else:
            result = "🟢 ON-TIME DELIVERY"
            confidence = prediction_proba[0] * 100

        logger.info(f"Prediction: {result} (Confidence: {confidence:.2f}%)")

        return render_template(
            'result.html',
            prediction=result,
            confidence=round(confidence, 2)
        )

    except Exception as e:
        logger.error(f"Prediction Error: {e}")

        return render_template(
            'result.html',
            prediction=f"Error: {str(e)}"
        )

# ===================================
# RUN FLASK APP
# ===================================

if __name__ == '__main__':
    app.run(debug=True)