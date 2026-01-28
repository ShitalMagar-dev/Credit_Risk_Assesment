"""
Simple script to make predictions with a trained model
"""

from credit_risk_model import CreditRiskModel

def main():
    print("=== CREDIT RISK PREDICTION SYSTEM ===")
    
    # Initialize and train the model
    print("Loading and training model...")
    model = CreditRiskModel('credit_risk_dataset (1).csv')
    
    # Load and preprocess data
    model.load_data()
    model.preprocess_data()
    
    # Train models (simplified - just Random Forest for speed)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(model.X_train, model.y_train)
    model.best_model = rf_model
    
    # Test model performance
    y_pred_proba = rf_model.predict_proba(model.X_test)[:, 1]
    auc_score = roc_auc_score(model.y_test, y_pred_proba)
    print(f"Model AUC Score: {auc_score:.4f}")
    
    # Example predictions
    print("\n=== EXAMPLE PREDICTIONS ===")
    
    # Low risk customer
    low_risk_customer = {
        'age': 45,
        'income': 50000,
        'credit_amount': 3000,
        'duration': 12,
        'debt_to_income_ratio': 0.06,
        'credit_history_length': 5,
        'purpose': 'car',
        'employment_status': 'employed',
        'housing': 'own',
        'savings_account': 'rich',
        'checking_account': 'rich',
        'credit_to_income_ratio': 0.06,
        'monthly_payment': 250,
        'age_group': 'Middle',
        'income_group': 'Below_Avg'
    }
    
    # High risk customer
    high_risk_customer = {
        'age': 22,
        'income': 15000,
        'credit_amount': 8000,
        'duration': 6,
        'debt_to_income_ratio': 0.53,
        'credit_history_length': 0.5,
        'purpose': 'vacation',
        'employment_status': 'unemployed',
        'housing': 'rent',
        'savings_account': 'little',
        'checking_account': 'little',
        'credit_to_income_ratio': 0.53,
        'monthly_payment': 1333,
        'age_group': 'Young',
        'income_group': 'Low'
    }
    
    # Make predictions
    try:
        print("\n1. Low Risk Customer Profile:")
        risk_pred, risk_prob = model.predict_new_customer(low_risk_customer)
        print(f"   Prediction: {'DEFAULT RISK' if risk_pred == 1 else 'GOOD CUSTOMER'}")
        print(f"   Default Probability: {risk_prob:.2%}")
        
        print("\n2. High Risk Customer Profile:")
        risk_pred, risk_prob = model.predict_new_customer(high_risk_customer)
        print(f"   Prediction: {'DEFAULT RISK' if risk_pred == 1 else 'GOOD CUSTOMER'}")
        print(f"   Default Probability: {risk_prob:.2%}")
        
    except Exception as e:
        print(f"Prediction error: {e}")
    
    print("\n=== PREDICTION COMPLETE ===")

if __name__ == "__main__":
    main()