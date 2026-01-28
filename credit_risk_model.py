"""
Credit Risk Assessment - Binary Classification Model
Predicts loan default risk for customer applications
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

class CreditRiskModel:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.best_model = None
        
    def load_data(self):
        """Load and display basic information about the dataset"""
        self.df = pd.read_csv(self.data_path)
        print("=== DATASET LOADED ===")
        print(f"Shape: {self.df.shape}")
        print(f"Default rate: {self.df['credit_risk'].mean():.2%}")
        return self.df
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\n=== EXPLORATORY DATA ANALYSIS ===")
        
        # Create visualizations
        plt.figure(figsize=(15, 10))
        
        # Target distribution
        plt.subplot(2, 3, 1)
        self.df['credit_risk'].value_counts().plot(kind='bar')
        plt.title('Credit Risk Distribution')
        plt.xlabel('Credit Risk (0=Good, 1=Default)')
        
        # Age distribution by risk
        plt.subplot(2, 3, 2)
        self.df.boxplot(column='age', by='credit_risk', ax=plt.gca())
        plt.title('Age Distribution by Credit Risk')
        
        # Income distribution by risk
        plt.subplot(2, 3, 3)
        self.df.boxplot(column='income', by='credit_risk', ax=plt.gca())
        plt.title('Income Distribution by Credit Risk')
        
        # Credit amount distribution by risk
        plt.subplot(2, 3, 4)
        self.df.boxplot(column='credit_amount', by='credit_risk', ax=plt.gca())
        plt.title('Credit Amount Distribution by Risk')
        
        # Employment status vs risk
        plt.subplot(2, 3, 5)
        risk_by_employment = pd.crosstab(self.df['employment_status'], self.df['credit_risk'], normalize='index')
        risk_by_employment.plot(kind='bar', ax=plt.gca())
        plt.title('Default Rate by Employment Status')
        plt.xticks(rotation=45)
        
        # Purpose vs risk
        plt.subplot(2, 3, 6)
        risk_by_purpose = pd.crosstab(self.df['purpose'], self.df['credit_risk'], normalize='index')
        risk_by_purpose.plot(kind='bar', ax=plt.gca())
        plt.title('Default Rate by Loan Purpose')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('eda_plots.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def preprocess_data(self):
        """Preprocess the data for machine learning"""
        print("\n=== DATA PREPROCESSING ===")
        
        # Separate features and target
        X = self.df.drop('credit_risk', axis=1)
        y = self.df['credit_risk']
        
        # Encode categorical variables
        categorical_columns = X.select_dtypes(include=['object']).columns
        
        for col in categorical_columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            self.label_encoders[col] = le
            
        print(f"Encoded {len(categorical_columns)} categorical columns")
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale numerical features
        numerical_columns = X.select_dtypes(include=[np.number]).columns
        self.X_train[numerical_columns] = self.scaler.fit_transform(self.X_train[numerical_columns])
        self.X_test[numerical_columns] = self.scaler.transform(self.X_test[numerical_columns])
        
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_models(self):
        """Train multiple models and compare performance"""
        print("\n=== MODEL TRAINING ===")
        
        # Define models to test
        models = {
            'Logistic Regression': LogisticRegression(random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'SVM': SVC(probability=True, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Cross-validation
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='roc_auc')
            
            # Fit model
            model.fit(self.X_train, self.y_train)
            
            # Predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            # Metrics
            auc_score = roc_auc_score(self.y_test, y_pred_proba)
            
            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'test_auc': auc_score,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            print(f"Test AUC: {auc_score:.4f}")
        
        # Select best model
        best_model_name = max(results.keys(), key=lambda x: results[x]['test_auc'])
        self.best_model = results[best_model_name]['model']
        
        print(f"\nBest Model: {best_model_name}")
        print(f"Best Test AUC: {results[best_model_name]['test_auc']:.4f}")
        
        return results
    
    def evaluate_model(self, results):
        """Evaluate the best model with detailed metrics"""
        print("\n=== MODEL EVALUATION ===")
        
        best_model_name = max(results.keys(), key=lambda x: results[x]['test_auc'])
        best_result = results[best_model_name]
        
        y_pred = best_result['predictions']
        y_pred_proba = best_result['probabilities']
        
        # Classification report
        print(f"\nClassification Report for {best_model_name}:")
        print(classification_report(self.y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        
        plt.figure(figsize=(12, 5))
        
        # Confusion Matrix
        plt.subplot(1, 2, 1)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {best_model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        # ROC Curve
        plt.subplot(1, 2, 2)
        fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
        auc_score = roc_auc_score(self.y_test, y_pred_proba)
        
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return best_model_name, auc_score
    
    def feature_importance(self):
        """Display feature importance for tree-based models"""
        if hasattr(self.best_model, 'feature_importances_'):
            print("\n=== FEATURE IMPORTANCE ===")
            
            feature_names = self.X_train.columns
            importances = self.best_model.feature_importances_
            
            # Create feature importance dataframe
            feature_imp = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print(feature_imp.head(10))
            
            # Plot feature importance
            plt.figure(figsize=(10, 6))
            sns.barplot(data=feature_imp.head(10), x='importance', y='feature')
            plt.title('Top 10 Feature Importances')
            plt.xlabel('Importance')
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            return feature_imp
        else:
            print("Feature importance not available for this model type")
            return None
    
    def predict_new_customer(self, customer_data):
        """Predict credit risk for a new customer"""
        if self.best_model is None:
            raise ValueError("Model not trained yet. Please train the model first.")
        
        # Preprocess the new data (encode categorical variables and scale)
        customer_df = pd.DataFrame([customer_data])
        
        # Encode categorical variables
        for col, encoder in self.label_encoders.items():
            if col in customer_df.columns:
                customer_df[col] = encoder.transform(customer_df[col])
        
        # Scale numerical features
        numerical_columns = customer_df.select_dtypes(include=[np.number]).columns
        customer_df[numerical_columns] = self.scaler.transform(customer_df[numerical_columns])
        
        # Make prediction
        risk_probability = self.best_model.predict_proba(customer_df)[0, 1]
        risk_prediction = self.best_model.predict(customer_df)[0]
        
        return risk_prediction, risk_probability
    
    def run_complete_pipeline(self):
        """Run the complete machine learning pipeline"""
        print("Starting Credit Risk Assessment Pipeline...")
        
        # Load data
        self.load_data()
        
        # Explore data
        self.explore_data()
        
        # Preprocess data
        self.preprocess_data()
        
        # Train models
        results = self.train_models()
        
        # Evaluate best model
        best_model_name, best_auc = self.evaluate_model(results)
        
        # Feature importance
        feature_imp = self.feature_importance()
        
        print(f"\n=== PIPELINE COMPLETE ===")
        print(f"Best Model: {best_model_name}")
        print(f"Best AUC Score: {best_auc:.4f}")
        
        return results, feature_imp

# Example usage
if __name__ == "__main__":
    # Initialize the model
    credit_model = CreditRiskModel('credit_risk_dataset (1).csv')
    
    # Run complete pipeline
    results, feature_importance = credit_model.run_complete_pipeline()
    
    # Example prediction for a new customer
    print("\n=== EXAMPLE PREDICTION ===")
    new_customer = {
        'age': 35,
        'income': 25000,
        'credit_amount': 5000,
        'duration': 12,
        'debt_to_income_ratio': 0.2,
        'credit_history_length': 3,
        'purpose': 'car',
        'employment_status': 'employed',
        'housing': 'own',
        'savings_account': 'moderate',
        'checking_account': 'moderate',
        'credit_to_income_ratio': 0.2,
        'monthly_payment': 416.67,
        'age_group': 'Adult',
        'income_group': 'Low'
    }
    
    try:
        risk_pred, risk_prob = credit_model.predict_new_customer(new_customer)
        print(f"Risk Prediction: {'Default' if risk_pred == 1 else 'Good'}")
        print(f"Default Probability: {risk_prob:.2%}")
    except Exception as e:
        print(f"Prediction error: {e}")