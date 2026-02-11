# Sepsis Prediction Model

This project implements a machine learning model to predict sepsis in patients based on various clinical parameters, with both a command-line interface and a web application.

## Features

The model uses the following clinical parameters to predict sepsis:
- **Age** (years)
- **Gender** (M/F)
- **Heart Rate** (beats per minute)
- **Number of Visits** (count)
- **Respiratory Rate** (breaths per minute)
- **WBC Count** (white blood cells per μL)
- **Body Temperature** (°C)
- **Blood Pressure** (Systolic and Diastolic in mmHg)
- **Blood Lactate Level** (mmol/L)
- **Platelet Count** (cells per μL)
- **Oxygen Saturation** (%)

## Files Description

- `sepsis_dataset.csv` - Synthetic dataset with 500 records (250 positive, 250 negative sepsis cases)
- `model.py` - Script to train the machine learning model and save it as `model.pkl`
- `predict_sepsis.py` - Script to demonstrate how to use the trained model for predictions
- `app.py` - Flask web application for sepsis prediction
- `templates/index.html` - Web interface template
- `run_app.py` - Application launcher with dependency checks
- `requirements.txt` - Python dependencies
- `README.md` - This documentation file

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Train the Model

Run the model training script:
```bash
python model.py
```

This will:
- Load the sepsis dataset
- Preprocess the data
- Train multiple machine learning models (Random Forest, Gradient Boosting, Logistic Regression, SVM)
- Select the best performing model based on AUC score
- Save the model as `model.pkl`
- Display training results and metrics

### Step 2: Use the Web Application

#### Option A: Using the launcher (Recommended)
```bash
python run_app.py
```

#### Option B: Direct Flask execution
```bash
python app.py
```

The web application will be available at: **http://localhost:5000**

### Step 3: Make Predictions via Web Interface

1. Open your web browser and go to `http://localhost:5000`
2. Fill in the patient data form with clinical parameters
3. Click "Predict Sepsis Risk"
4. View the results showing:
   - Sepsis probability (percentage)
   - Prediction (Yes/No)
   - Risk level (Low/Medium/High)

### Step 4: Command Line Predictions (Optional)

Use the trained model to make predictions via command line:
```bash
python predict_sepsis.py
```

This will:
- Load the saved model
- Demonstrate example predictions for different patient scenarios
- Show how to interpret the results

## Web Application Features

### User Interface
- **Modern, responsive design** with Bootstrap 5
- **Organized form sections** for different types of clinical data
- **Real-time validation** with input constraints
- **Loading indicators** during prediction
- **Color-coded risk levels** (Green=Low, Yellow=Medium, Red=High)

### API Endpoints
- `GET /` - Main web interface
- `POST /predict` - Form-based prediction endpoint
- `POST /api/predict` - JSON API endpoint for programmatic access
- `GET /health` - Health check endpoint

### API Usage Example
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 65,
    "gender": "M",
    "heart_rate": 120,
    "no_of_visits": 3,
    "respiratory_rate": 25,
    "wbc_count": 15000,
    "body_temperature": 38.5,
    "systolic_bp": 90,
    "diastolic_bp": 60,
    "blood_lactate": 3.0,
    "platelet_count": 150000,
    "oxygen_saturation": 85
  }'
```

## Model Performance

The model training script evaluates multiple algorithms and selects the best one based on:
- **Accuracy**: Overall prediction accuracy
- **AUC Score**: Area Under the ROC Curve (primary metric for selection)
- **Cross-validation**: 5-fold cross-validation accuracy

## Making Custom Predictions

You can use the model in your own code:

```python
import pickle
import numpy as np

# Load the model
with open('model.pkl', 'rb') as f:
    model_data = pickle.load(f)
model = model_data['model']

# Prepare patient data
patient_data = np.array([[
    65,    # age
    1,     # gender (1 for M, 0 for F)
    120,   # heart_rate
    3,     # no_of_visits
    25,    # respiratory_rate
    15000, # wbc_count
    38.5,  # body_temperature
    90,    # systolic_bp
    60,    # diastolic_bp
    3.0,   # blood_lactate
    150000,# platelet_count
    85     # oxygen_saturation
]])

# Make prediction
probability = model.predict_proba(patient_data)[0][1]
prediction = model.predict(patient_data)[0]

print(f"Sepsis probability: {probability:.4f}")
print(f"Sepsis prediction: {'Yes' if prediction == 1 else 'No'}")
```

## Dataset Information

The synthetic dataset contains:
- **500 total records**
- **250 positive sepsis cases**
- **250 negative sepsis cases**
- **12 features** per patient
- Realistic clinical values based on medical literature

## Model Features

- **Data Preprocessing**: Automatic scaling and categorical encoding
- **Multiple Algorithms**: Tests Random Forest, Gradient Boosting, Logistic Regression, and SVM
- **Model Selection**: Automatically selects the best performing model
- **Cross-validation**: Ensures robust performance evaluation
- **Easy Deployment**: Simple pickle format for easy integration
- **Web Interface**: User-friendly Flask application

## Risk Interpretation

- **High Risk**: Probability > 0.7
- **Medium Risk**: Probability 0.3 - 0.7
- **Low Risk**: Probability < 0.3

## Troubleshooting

### Web Application Issues
1. **Port already in use**: Change the port in `app.py` or kill the process using port 5000
2. **Model not found**: Run `python model.py` first to train the model
3. **Dependencies missing**: Run `pip install -r requirements.txt`

### General Issues
1. Ensure all dependencies are installed: `pip install -r requirements.txt`
2. Make sure `sepsis_dataset.csv` is in the same directory as `model.py`
3. Check that you have sufficient disk space for the model file
4. Verify Python version compatibility (Python 3.7+ recommended)

## Notes

- This is a synthetic dataset for demonstration purposes
- In clinical practice, always validate models with real patient data
- Consult healthcare professionals for medical decisions
- The model should be used as a decision support tool, not as the sole basis for treatment decisions
- The web application is designed for educational and research purposes

## Development

To modify the web application:
- Edit `app.py` for backend logic
- Edit `templates/index.html` for frontend design
- Add new routes in `app.py` for additional functionality
- Modify the model training in `model.py` for different algorithms 