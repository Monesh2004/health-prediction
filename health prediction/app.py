from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
try:
    model = joblib.load('model.pkl')
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        data = request.get_json()
        
        # Features map:
        # Age, Gender, BP, Sugar, Chol, Weight, Height, Smoking, History, Fatigue, BlurryVision, ShortBreath, ChestPain
        
        # Helper to safely get int
        def get_int(val):
            return int(val) if val else 0
        
        # Parse symptoms from list (assuming frontend sends array of strings)
        # OR separate keys. Let's assume frontend sends boolean flags or 0/1 for specific symptom keys
        # Update: Frontend will send specific keys for simplicity with the form.
        
        features = [
            float(data['age']),
            int(data['gender']),
            float(data['bp']),
            float(data['sugar']),
            float(data['chol']),
            float(data['weight']),
            float(data['height']),
            int(data['smoking']),
            int(data['history']),
            # Symptoms
            get_int(data.get('symptom_fatigue')),
            get_int(data.get('symptom_blurry')),
            get_int(data.get('symptom_breath')),
            get_int(data.get('symptom_pain'))
        ]
        
        final_features = [np.array(features)]
        
        # Predict
        prediction = model.predict(final_features)
        proba = model.predict_proba(final_features)
        
        # Targets: Diabetes, HeartDisease, Hypertension, Stroke, Obesity
        # Names must match training order
        targets = [
            {'key': 'diabetes', 'name': 'Diabetes', 'msg_high': 'Consult a diabetologist.', 'msg_low': 'Healthy sugar levels.'},
            {'key': 'heart', 'name': 'Heart Disease', 'msg_high': 'Cardiology consult recommended.', 'msg_low': 'Heart health is good.'},
            {'key': 'hypertension', 'name': 'Hypertension', 'msg_high': 'Monitor BP daily.', 'msg_low': 'Blood pressure is normal.'},
            {'key': 'stroke', 'name': 'Stroke Risk', 'msg_high': 'Immediate attention needed.', 'msg_low': 'Low risk of stroke.'},
            {'key': 'obesity', 'name': 'Obesity', 'msg_high': 'Weight management required.', 'msg_low': 'Healthy weight range.'}
        ]
        
        result = {}
        
        for i, t in enumerate(targets):
            is_risk = bool(prediction[0][i])
            # Proba: list of arrays. proba[i] is [P(0), P(1)]
            probability = round(proba[i][0][1] * 100, 2)
            
            result[t['key']] = {
                'name': t['name'],
                'risk': 'High' if is_risk else 'Low',
                'probability': probability,
                'message': t['msg_high'] if is_risk else t['msg_low']
            }
        
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
