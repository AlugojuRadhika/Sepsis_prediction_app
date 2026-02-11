import pickle
import numpy as np

def load_model(model_path='model.pkl'):
    """
    Load the trained sepsis prediction model
    """
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    return model_data['model'], model_data['feature_names']

def predict_sepsis(model, age, gender, heart_rate, no_of_visits, respiratory_rate, 
                  wbc_count, body_temperature, systolic_bp, diastolic_bp, 
                  blood_lactate, platelet_count, oxygen_saturation):
    """
    Predict sepsis probability for a single patient
    
    Parameters:
    - age: int
    - gender: str ('M' or 'F')
    - heart_rate: int (bpm)
    - no_of_visits: int
    - respiratory_rate: int (breaths per minute)
    - wbc_count: int (cells/μL)
    - body_temperature: float (°C)
    - systolic_bp: int (mmHg)
    - diastolic_bp: int (mmHg)
    - blood_lactate: float (mmol/L)
    - platelet_count: int (cells/μL)
    - oxygen_saturation: int (%)
    
    Returns:
    - probability: float (0-1)
    - prediction: int (0 or 1)
    """
    # Create input array
    input_data = np.array([[
        age, 1 if gender.upper() == 'M' else 0, heart_rate, no_of_visits,
        respiratory_rate, wbc_count, body_temperature, systolic_bp, diastolic_bp,
        blood_lactate, platelet_count, oxygen_saturation
    ]])
    
    # Make prediction
    probability = model.predict_proba(input_data)[0][1]
    prediction = model.predict(input_data)[0]
    
    return probability, prediction

def main():
    """
    Example usage of the sepsis prediction model
    """
    try:
        # Load the model
        print("Loading sepsis prediction model...")
        model, feature_names = load_model()
        print(f"Model loaded successfully!")
        print(f"Features: {feature_names}")
        
        # Example predictions
        print("\n=== Example Predictions ===")
        
        # Example 1: High-risk patient
        print("\nExample 1 - High-risk patient:")
        prob1, pred1 = predict_sepsis(
            model, age=75, gender='M', heart_rate=130, no_of_visits=4,
            respiratory_rate=28, wbc_count=18000, body_temperature=39.2,
            systolic_bp=85, diastolic_bp=55, blood_lactate=4.5,
            platelet_count=120000, oxygen_saturation=82
        )
        print(f"  Sepsis probability: {prob1:.4f}")
        print(f"  Sepsis prediction: {'Yes' if pred1 == 1 else 'No'}")
        print(f"  Risk level: {'High' if prob1 > 0.7 else 'Medium' if prob1 > 0.3 else 'Low'}")
        
        # Example 2: Low-risk patient
        print("\nExample 2 - Low-risk patient:")
        prob2, pred2 = predict_sepsis(
            model, age=35, gender='F', heart_rate=75, no_of_visits=1,
            respiratory_rate=16, wbc_count=8000, body_temperature=37.0,
            systolic_bp=120, diastolic_bp=80, blood_lactate=1.2,
            platelet_count=250000, oxygen_saturation=98
        )
        print(f"  Sepsis probability: {prob2:.4f}")
        print(f"  Sepsis prediction: {'Yes' if pred2 == 1 else 'No'}")
        print(f"  Risk level: {'High' if prob2 > 0.7 else 'Medium' if prob2 > 0.3 else 'Low'}")
        
        # Example 3: Medium-risk patient
        print("\nExample 3 - Medium-risk patient:")
        prob3, pred3 = predict_sepsis(
            model, age=60, gender='F', heart_rate=100, no_of_visits=2,
            respiratory_rate=22, wbc_count=12000, body_temperature=38.0,
            systolic_bp=105, diastolic_bp=70, blood_lactate=2.5,
            platelet_count=180000, oxygen_saturation=90
        )
        print(f"  Sepsis probability: {prob3:.4f}")
        print(f"  Sepsis prediction: {'Yes' if pred3 == 1 else 'No'}")
        print(f"  Risk level: {'High' if prob3 > 0.7 else 'Medium' if prob3 > 0.3 else 'Low'}")
        
        print("\n=== Model Usage Instructions ===")
        print("To use this model in your application:")
        print("1. Load the model using load_model('model.pkl')")
        print("2. Call predict_sepsis() with patient data")
        print("3. Interpret the probability and prediction results")
        
    except FileNotFoundError:
        print("Error: model.pkl not found. Please run model.py first to train and save the model.")
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main() 