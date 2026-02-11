import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
import pickle
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(file_path='sepsis_dataset.csv'):
    """
    Load and preprocess the sepsis dataset
    """
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Sepsis distribution:\n{df['sepsis'].value_counts()}")
    
    # Separate features and target
    X = df.drop('sepsis', axis=1)
    y = df['sepsis']
    
    # Handle categorical variables
    le = LabelEncoder()
    X['gender'] = le.fit_transform(X['gender'])
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, X.columns.tolist()

def train_models(X_train, X_test, y_train, y_test, feature_names):
    """
    Train multiple models and select the best one
    """
    print("\nTraining models...")
    
    # Define models to try
    models = {
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    best_model = None
    best_score = 0
    best_model_name = ""
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Create pipeline with scaling
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', model)
        ])
        
        # Train the model
        pipeline.fit(X_train, y_train)
        
        # Make predictions
        y_pred = pipeline.predict(X_test)
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        # Cross-validation score
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='accuracy')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        results[name] = {
            'model': pipeline,
            'accuracy': accuracy,
            'auc_score': auc_score,
            'cv_mean': cv_mean,
            'cv_std': cv_std,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"{name} Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  AUC Score: {auc_score:.4f}")
        print(f"  CV Accuracy: {cv_mean:.4f} (+/- {cv_std * 2:.4f})")
        
        # Select best model based on AUC score
        if auc_score > best_score:
            best_score = auc_score
            best_model = pipeline
            best_model_name = name
    
    print(f"\nBest model: {best_model_name} (AUC: {best_score:.4f})")
    
    # Print detailed results for best model
    print(f"\nDetailed results for {best_model_name}:")
    print("Classification Report:")
    print(classification_report(y_test, results[best_model_name]['predictions']))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, results[best_model_name]['predictions']))
    
    return best_model, results, feature_names

def save_model(model, feature_names, filename='model.pkl'):
    """
    Save the trained model and metadata
    """
    model_data = {
        'model': model,
        'feature_names': feature_names,
        'model_info': {
            'type': 'Sepsis Prediction Model',
            'features': feature_names,
            'target': 'sepsis'
        }
    }
    
    with open(filename, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\nModel saved as {filename}")

def create_prediction_function(model, feature_names):
    """
    Create a simple prediction function for demonstration
    """
    def predict_sepsis(age, gender, heart_rate, no_of_visits, respiratory_rate, 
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
    
    return predict_sepsis

def main():
    """
    Main function to train and save the model
    """
    print("=== Sepsis Prediction Model Training ===")
    
    try:
        # Load and preprocess data
        X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data()
        
        # Train models
        best_model, results, feature_names = train_models(X_train, X_test, y_train, y_test, feature_names)
        
        # Save the model
        save_model(best_model, feature_names)
        
        # Create and test prediction function
        predict_func = create_prediction_function(best_model, feature_names)
        
        # Test prediction with sample data
        print("\n=== Sample Prediction Test ===")
        sample_prob, sample_pred = predict_func(
            age=65, gender='M', heart_rate=120, no_of_visits=3,
            respiratory_rate=25, wbc_count=15000, body_temperature=38.5,
            systolic_bp=90, diastolic_bp=60, blood_lactate=3.0,
            platelet_count=150000, oxygen_saturation=85
        )
        
        print(f"Sample patient prediction:")
        print(f"  Sepsis probability: {sample_prob:.4f}")
        print(f"  Sepsis prediction: {'Yes' if sample_pred == 1 else 'No'}")
        
        print("\n=== Model Training Complete ===")
        print("The model has been saved as 'model.pkl'")
        print("You can now use this model for sepsis predictions!")
        
    except Exception as e:
        print(f"Error during model training: {str(e)}")
        raise

if __name__ == "__main__":
    main() 