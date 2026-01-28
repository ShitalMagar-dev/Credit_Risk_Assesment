"""
Generate and save visualization plots for credit risk analysis
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def generate_all_plots():
    """Generate and save all visualization plots"""
    print("Loading dataset...")
    df = pd.read_csv('credit_risk_dataset (1).csv')
    
    # 1. EXPLORATORY DATA ANALYSIS PLOTS
    print("Generating EDA plots...")
    plt.figure(figsize=(15, 10))
    
    # Target distribution
    plt.subplot(2, 3, 1)
    df['credit_risk'].value_counts().plot(kind='bar', color=['green', 'red'])
    plt.title('Credit Risk Distribution')
    plt.xlabel('Credit Risk (0=Good, 1=Default)')
    plt.ylabel('Count')
    plt.xticks([0, 1], ['Good (0)', 'Default (1)'], rotation=0)
    
    # Age distribution by risk
    plt.subplot(2, 3, 2)
    good_customers = df[df['credit_risk'] == 0]['age']
    default_customers = df[df['credit_risk'] == 1]['age']
    plt.hist([good_customers, default_customers], bins=20, alpha=0.7, 
             label=['Good', 'Default'], color=['green', 'red'])
    plt.title('Age Distribution by Credit Risk')
    plt.xlabel('Age')
    plt.ylabel('Frequency')
    plt.legend()
    
    # Income distribution by risk
    plt.subplot(2, 3, 3)
    good_income = df[df['credit_risk'] == 0]['income']
    default_income = df[df['credit_risk'] == 1]['income']
    plt.hist([good_income, default_income], bins=20, alpha=0.7,
             label=['Good', 'Default'], color=['green', 'red'])
    plt.title('Income Distribution by Credit Risk')
    plt.xlabel('Income')
    plt.ylabel('Frequency')
    plt.legend()
    
    # Credit amount distribution by risk
    plt.subplot(2, 3, 4)
    good_credit = df[df['credit_risk'] == 0]['credit_amount']
    default_credit = df[df['credit_risk'] == 1]['credit_amount']
    plt.hist([good_credit, default_credit], bins=20, alpha=0.7,
             label=['Good', 'Default'], color=['green', 'red'])
    plt.title('Credit Amount Distribution by Risk')
    plt.xlabel('Credit Amount')
    plt.ylabel('Frequency')
    plt.legend()
    
    # Employment status vs risk
    plt.subplot(2, 3, 5)
    employment_risk = pd.crosstab(df['employment_status'], df['credit_risk'], normalize='index')
    employment_risk.plot(kind='bar', ax=plt.gca(), color=['green', 'red'])
    plt.title('Default Rate by Employment Status')
    plt.xlabel('Employment Status')
    plt.ylabel('Default Rate')
    plt.xticks(rotation=45)
    plt.legend(['Good', 'Default'])
    
    # Purpose vs risk
    plt.subplot(2, 3, 6)
    purpose_risk = pd.crosstab(df['purpose'], df['credit_risk'], normalize='index')
    purpose_risk.plot(kind='bar', ax=plt.gca(), color=['green', 'red'])
    plt.title('Default Rate by Loan Purpose')
    plt.xlabel('Loan Purpose')
    plt.ylabel('Default Rate')
    plt.xticks(rotation=45)
    plt.legend(['Good', 'Default'])
    
    plt.tight_layout()
    plt.savefig('eda_plots.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: eda_plots.png")
    plt.close()
    
    # 2. TRAIN MODEL AND GENERATE EVALUATION PLOTS
    print("Training model and generating evaluation plots...")
    
    # Prepare data
    X = df.drop('credit_risk', axis=1)
    y = df['credit_risk']
    
    # Encode categorical variables
    categorical_columns = X.select_dtypes(include=['object']).columns
    label_encoders = {}
    
    for col in categorical_columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
    
    # Split and scale data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    numerical_columns = X.select_dtypes(include=[np.number]).columns
    X_train[numerical_columns] = scaler.fit_transform(X_train[numerical_columns])
    X_test[numerical_columns] = scaler.transform(X_test[numerical_columns])
    
    # Train Random Forest model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = rf_model.predict(X_test)
    y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    
    # Generate evaluation plots
    plt.figure(figsize=(15, 5))
    
    # Confusion Matrix
    plt.subplot(1, 3, 1)
    cm = confusion_matrix(y_test, y_pred)
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks([0, 1], ['Good', 'Default'])
    plt.yticks([0, 1], ['Good', 'Default'])
    
    # ROC Curve
    plt.subplot(1, 3, 2)
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    
    # Feature Importance
    plt.subplot(1, 3, 3)
    feature_names = X.columns
    importances = rf_model.feature_importances_
    
    # Get top 10 features
    indices = np.argsort(importances)[::-1][:10]
    top_features = [feature_names[i] for i in indices]
    top_importances = [importances[i] for i in indices]
    
    plt.barh(range(len(top_features)), top_importances)
    plt.yticks(range(len(top_features)), top_features)
    plt.xlabel('Importance')
    plt.title('Top 10 Feature Importances')
    plt.gca().invert_yaxis()
    
    plt.tight_layout()
    plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: model_evaluation.png")
    plt.close()
    
    # 3. FEATURE IMPORTANCE DETAILED PLOT
    plt.figure(figsize=(10, 8))
    
    # Sort all features by importance
    feature_imp_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=True)
    
    # Plot all features
    plt.barh(range(len(feature_imp_df)), feature_imp_df['importance'])
    plt.yticks(range(len(feature_imp_df)), feature_imp_df['feature'])
    plt.xlabel('Feature Importance')
    plt.title('All Feature Importances - Random Forest Model')
    plt.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_importance_detailed.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: feature_importance_detailed.png")
    plt.close()
    
    # Print summary
    print(f"\n=== MODEL PERFORMANCE SUMMARY ===")
    print(f"AUC Score: {auc_score:.4f}")
    print(f"Accuracy: {(y_pred == y_test).mean():.4f}")
    
    # Print top features
    print(f"\n=== TOP 5 MOST IMPORTANT FEATURES ===")
    for i, (feature, importance) in enumerate(zip(top_features[:5], top_importances[:5])):
        print(f"{i+1}. {feature}: {importance:.4f}")
    
    print(f"\n=== SAVED FILES ===")
    print("📊 eda_plots.png - Exploratory data analysis")
    print("📈 model_evaluation.png - Model performance metrics")
    print("📋 feature_importance_detailed.png - All feature importances")
    
    return auc_score

if __name__ == "__main__":
    generate_all_plots()