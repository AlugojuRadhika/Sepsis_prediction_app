from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import pickle
import numpy as np
import os
from auth import register_user, login_user, logout_user, get_user_by_session, require_login

app = Flask(__name__)
app.secret_key = 'sepsis_secret_key_2024'  # Change this in production

# Load the trained model
def load_model():
    """Load the trained sepsis prediction model"""
    try:
        with open('model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        return model_data['model'], model_data['feature_names']
    except FileNotFoundError:
        print("Error: model.pkl not found. Please run model.py first to train the model.")
        return None, None

# Load model at startup
model, feature_names = load_model()

def predict_sepsis(patient_data):
    """
    Predict sepsis probability for patient data
    
    Parameters:
    - patient_data: dict containing patient information
    
    Returns:
    - probability: float (0-1)
    - prediction: int (0 or 1)
    - risk_level: str
    """
    if model is None:
        return None, None, "Model not available"
    
    try:
        # Create input array in the correct order
        input_data = np.array([[
            patient_data['age'],
            1 if patient_data['gender'].upper() == 'M' else 0,
            patient_data['heart_rate'],
            patient_data['no_of_visits'],
            patient_data['respiratory_rate'],
            patient_data['wbc_count'],
            patient_data['body_temperature'],
            patient_data['systolic_bp'],
            patient_data['diastolic_bp'],
            patient_data['blood_lactate'],
            patient_data['platelet_count'],
            patient_data['oxygen_saturation']
        ]])
        
        # Make prediction
        probability = model.predict_proba(input_data)[0][1]
        prediction = model.predict(input_data)[0]
        
        # Determine risk level
        if probability > 0.7:
            risk_level = "High Risk"
        elif probability > 0.3:
            risk_level = "Medium Risk"
        else:
            risk_level = "Low Risk"
        
        return probability, prediction, risk_level
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        return None, None, "Prediction Error"

@app.route('/')
def landing():
    return render_template('landing.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        success, result = login_user(username, password)
        if success:
            session['session_token'] = result
            return redirect(url_for('form'))
        else:
            return render_template('login.html', error=result)
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        full_name = request.form['full_name']
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        if password != confirm_password:
            return render_template('register.html', error="Passwords do not match.")
        success, result = register_user(username, email, password, full_name)
        if success:
            return render_template('register.html', success="Registration successful! Please login.")
        else:
            return render_template('register.html', error=result)
    return render_template('register.html')

@app.route('/logout')
def logout():
    session_token = session.get('session_token')
    if session_token:
        logout_user(session_token)
        session.pop('session_token', None)
    return redirect(url_for('login'))

@app.route('/form')
@require_login
def form():
    user = get_user_by_session(session.get('session_token'))
    return render_template('form.html', user=user)

@app.route('/predict', methods=['POST'])
@require_login
def predict():
    """Handle form submission and return prediction results"""
    try:
        print("Received prediction request")
        print(f"Form data: {request.form}")
        
        # Get form data
        patient_data = {
            'age': int(request.form['age']),
            'gender': request.form['gender'],
            'heart_rate': int(request.form['heart_rate']),
            'no_of_visits': int(request.form['no_of_visits']),
            'respiratory_rate': int(request.form['respiratory_rate']),
            'wbc_count': int(request.form['wbc_count']),
            'body_temperature': float(request.form['body_temperature']),
            'systolic_bp': int(request.form['systolic_bp']),
            'diastolic_bp': int(request.form['diastolic_bp']),
            'blood_lactate': float(request.form['blood_lactate']),
            'platelet_count': int(request.form['platelet_count']),
            'oxygen_saturation': int(request.form['oxygen_saturation'])
        }
        
        print(f"Processed patient data: {patient_data}")
        
        # Make prediction
        probability, prediction, risk_level = predict_sepsis(patient_data)
        
        if probability is None:
            return jsonify({
                'error': 'Prediction failed. Please check if model.pkl exists.'
            })
        
        # Prepare response
        result = {
            'probability': round(probability, 4),
            'prediction': 'Yes' if prediction == 1 else 'No',
            'risk_level': risk_level,
            'patient_data': patient_data,
            'success': True
        }
        
        print(f"Prediction result: {result}")
        return jsonify(result)
        
    except Exception as e:
        print(f"Exception in prediction: {e}")
        return jsonify({
            'error': f'An error occurred: {str(e)}'
        })

@app.route('/api/predict', methods=['POST'])
@require_login
def api_predict():
    """API endpoint for programmatic access"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate required fields
        required_fields = [
            'age', 'gender', 'heart_rate', 'no_of_visits', 'respiratory_rate',
            'wbc_count', 'body_temperature', 'systolic_bp', 'diastolic_bp',
            'blood_lactate', 'platelet_count', 'oxygen_saturation'
        ]
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Make prediction
        probability, prediction, risk_level = predict_sepsis(data)
        
        if probability is None:
            return jsonify({'error': 'Prediction failed'}), 500
        
        return jsonify({
            'probability': round(probability, 4),
            'prediction': prediction,
            'risk_level': risk_level,
            'success': True
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    if model is not None:
        return jsonify({'status': 'healthy', 'model_loaded': True})
    else:
        return jsonify({'status': 'unhealthy', 'model_loaded': False}), 500

if __name__ == '__main__':
    # Check if model exists
    if not os.path.exists('model.pkl'):
        print("Warning: model.pkl not found. Please run model.py first to train the model.")
        print("The application will start but predictions will not work.")
    
    app.run(debug=True, host='0.0.0.0', port=5000) 