import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Load dataset
df = pd.read_csv(r"C:\Users\MOHAMMAD UMAR\PycharmProjects\BioIntel-Organ-Health\multi_organ_dataset.csv")

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)
print("\nColumns:\n", df.columns)

# -----------------------------
# STEP 1: Split features/labels
# -----------------------------

# Input features (X)
X = df[['heart_rate', 'blood_pressure_sys', 'blood_pressure_dia', 'spo2',
        'temperature', 'respiratory_rate', 'creatinine', 'bilirubin', 'platelets']]

# Output labels (Y)
Y = df[['heart_problem', 'lung_problem', 'liver_problem', 'kidney_problem',
        'brain_problem', 'pancreas_problem', 'gallbladder_problem',
        'intestine_problem', 'thyroid_problem', 'spleen_problem']]

# -----------------------------
# STEP 2: Scale features
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# STEP 3: Train/test split
# -----------------------------
X_train, X_test, Y_train, Y_test = train_test_split(
    X_scaled, Y, test_size=0.2, random_state=42
)

# -----------------------------
# STEP 4: Train Multi-Output Model
# -----------------------------
model = MultiOutputClassifier(RandomForestClassifier(n_estimators=200, random_state=42))
model.fit(X_train, Y_train)

# -----------------------------
# STEP 5: Evaluate model
# -----------------------------
pred = model.predict(X_test)
print("\nModel Accuracy:", accuracy_score(Y_test, pred))

print("\nClassification Report:\n", classification_report(Y_test, pred))

# -----------------------------
# STEP 6: Save model for Flask
# -----------------------------
pickle.dump(model, open("biointel_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("\nModel saved as biointel_model.pkl")
print("Scaler saved as scaler.pkl")
