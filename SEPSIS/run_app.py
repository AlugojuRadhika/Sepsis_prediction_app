#!/usr/bin/env python3
"""
Sepsis Prediction Web Application Launcher
"""

import os
import sys
import subprocess

def check_dependencies():
    """Check if required packages are installed"""
    try:
        import flask
        import pandas
        import numpy
        import sklearn
        print("✓ All required packages are installed")
        return True
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        print("Please install requirements: pip install -r requirements.txt")
        return False

def check_model():
    """Check if the trained model exists"""
    if os.path.exists('model.pkl'):
        print("✓ Trained model found (model.pkl)")
        return True
    else:
        print("✗ Trained model not found (model.pkl)")
        print("Please run 'python model.py' first to train the model")
        return False

def main():
    """Main launcher function"""
    print("=== Sepsis Prediction Web Application ===")
    print()
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check model
    if not check_model():
        print("\nTo train the model, run:")
        print("  python model.py")
        print("\nThen run this script again.")
        sys.exit(1)
    
    print("\n=== Starting Flask Application ===")
    print("The web application will be available at: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    print()
    
    # Start Flask app
    try:
        from app import app
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n\nServer stopped by user")
    except Exception as e:
        print(f"\nError starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 