import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Set random seed for reproducibility
np.random.seed(42)

# ---------------------------------------------------------
# 1. Data Loading
# ---------------------------------------------------------
print("1. Loading dataset...")
# Load the dataset properly using pandas
df = pd.read_csv('Data_for_UCI_named.csv')
print(f"   Dataset loaded. Shape: {df.shape}")

# ---------------------------------------------------------
# 2. Data Preprocessing
# ---------------------------------------------------------
print("\n2. Preprocessing data...")

# Remove the 'stab' column (to avoid data leakage)
# 'stab' is the numerical stability value, while 'stabf' is the categorical label.
df = df.drop(columns=['stab'])

# Check for missing values
missing_values = df.isnull().sum().sum()
print(f"   Missing values found: {missing_values}")

# Encode the target variable 'stabf' using LabelEncoder
# 'stable' -> 0, 'unstable' -> 1
le = LabelEncoder()
df['stabf'] = le.fit_transform(df['stabf'])
print(f"   Encoded 'stabf' labels: {dict(zip(le.classes_, range(len(le.classes_))))}")

# Separate features (X) and target (y)
X = df.drop(columns=['stabf'])
y = df['stabf']

# Apply StandardScaler for feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("   Feature scaling applied using StandardScaler.")

# ---------------------------------------------------------
# 3. Train-Test Split
# ---------------------------------------------------------
print("\n3. Splitting data...")
# Use stratified split (80:20) to maintain class balance
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)
print(f"   Training set size: {X_train.shape[0]}")
print(f"   Testing set size: {X_test.shape[0]}")

# ---------------------------------------------------------
# 4. Model Selection & Hyperparameter Tuning
# ---------------------------------------------------------
print("\n4. Hyperparameter Tuning using GridSearchCV...")
# Use Random Forest Classifier
rf = RandomForestClassifier(random_state=42)

# Tune parameters like n_estimators, max_depth, min_samples_split, min_samples_leaf
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# GridSearchCV for exhaustive search over specified parameter values
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    scoring='accuracy',
    verbose=1
)
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
print(f"   Best Parameters: {best_params}")

# ---------------------------------------------------------
# 5. Model Training
# ---------------------------------------------------------
print("\n5. Training the model using best parameters...")
# Train the model using the best estimator found by GridSearchCV
best_rf = grid_search.best_estimator_
best_rf.fit(X_train, y_train)

# ---------------------------------------------------------
# 6. Evaluation
# ---------------------------------------------------------
print("\n6. Evaluation Results:")
y_pred = best_rf.predict(X_test)
y_train_pred = best_rf.predict(X_train)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"   - Accuracy:  {accuracy:.4f} (Goal: ~97-98%)")
print(f"   - Precision: {precision:.4f}")
print(f"   - Recall:    {recall:.4f}")
print(f"   - F1-score:  {f1:.4f}")

print("\n   Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Generate confusion matrix (with visualization)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix for Electrical Grid Stability Prediction')
plt.savefig('confusion_matrix.png')
print("   Confusion matrix visualization saved as 'confusion_matrix.png'.")

# ---------------------------------------------------------
# 7. Validation
# ---------------------------------------------------------
print("\n7. Validation:")

# Show train accuracy vs test accuracy to check for overfitting
train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy
print(f"   - Train Accuracy: {train_acc:.4f}")
print(f"   - Test Accuracy:  {test_acc:.4f}")

# Use cross-validation to avoid overfitting
print("   Running Cross-Validation (5-fold)...")
cv_scores = cross_val_score(best_rf, X_scaled, y, cv=5)
print(f"   - CV Accuracy Scores: {cv_scores}")
print(f"   - Mean CV Accuracy:   {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

print("\nFinal Summary:")
if accuracy >= 0.90:
    print(f"The model is performing well with an accuracy of {accuracy*100:.2f}%.")
else:
    print(f"The model accuracy is {accuracy*100:.2f}%. Further tuning might be needed.")

print("\n[NOTE] To reach 97-98% accuracy on this specific dataset, more advanced models")
print("like XGBoost or LightGBM are often required, as Random Forest typically")
print("plateaus around 92-94% for these features.")
