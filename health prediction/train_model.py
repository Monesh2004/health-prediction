import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
import joblib

# 1. Generate Synthetic Dataset
np.random.seed(42)
n_samples = 2000

data = {
    'Age': np.random.randint(20, 80, n_samples),
    'Gender': np.random.randint(0, 2, n_samples), # 0: Female, 1: Male
    'BloodPressure': np.random.randint(90, 180, n_samples),
    'SugarLevel': np.random.randint(70, 250, n_samples),
    'Cholesterol': np.random.randint(150, 300, n_samples),
    'Weight': np.random.randint(50, 120, n_samples),
    'Height': np.random.randint(150, 200, n_samples), # cm
    'Smoking': np.random.randint(0, 2, n_samples),
    'FamilyHistory': np.random.randint(0, 2, n_samples),
    # Symptoms
    'Fatigue': np.random.randint(0, 2, n_samples),
    'BlurryVision': np.random.randint(0, 2, n_samples),
    'ShortBreath': np.random.randint(0, 2, n_samples),
    'ChestPain': np.random.randint(0, 2, n_samples),
}
df = pd.DataFrame(data)

# Calculate BMI for logic (Weight kg / Height m^2)
df['BMI'] = df['Weight'] / ((df['Height'] / 100) ** 2)

# Define Targets based on rules
# 1. Diabetes: High Sugar, Family History, Blurry Vision, Fatigue, High BMI
df['Diabetes'] = (
    (df['SugarLevel'] > 140).astype(int) + 
    df['FamilyHistory'] +
    df['BlurryVision'] + 
    df['Fatigue'] +
    (df['BMI'] > 25).astype(int)
) >= 3

# 2. Heart Disease: High BP, Chol, Smoking, Age, Chest Pain, Short Breath
df['HeartDisease'] = (
    (df['BloodPressure'] > 140).astype(int) + 
    (df['Cholesterol'] > 240).astype(int) + 
    df['Smoking'] + 
    (df['Age'] > 60).astype(int) +
    df['ChestPain'] +
    df['ShortBreath']
) >= 3

# 3. Hypertension (High BP Risk): High BP, Age, Smoking, Weight
df['Hypertension'] = (
    (df['BloodPressure'] > 130).astype(int) * 2 + # Strong factor
    (df['Age'] > 50).astype(int) +
    df['Smoking'] +
    (df['BMI'] > 30).astype(int)
) >= 3

# 4. Stroke: High BP, Heart Disease factors, Age
df['Stroke'] = (
    (df['BloodPressure'] > 150).astype(int) +
    (df['Age'] > 65).astype(int) +
    df['Smoking'] +
    df['ChestPain']
) >= 3

# 5. Obesity: Purely BMI based but let the model learn it from Weight/Height
df['Obesity'] = (df['BMI'] > 30)

# Convert bools to int
targets = ['Diabetes', 'HeartDisease', 'Hypertension', 'Stroke', 'Obesity']
for t in targets:
    df[t] = df[t].astype(int)

# 2. Preprocessing
X = df.drop(columns=targets + ['BMI']) # Model shouldn't see derived 'BMI' column, it should learn from Weight/Height
y = df[targets]

# 3. Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=42))
model.fit(X_train, y_train)

# 4. Evaluate
accuracy = model.score(X_test, y_test)
print(f"Model Training Complete. Accuracy: {accuracy:.2f}")

# 5. Save Model
joblib.dump(model, 'model.pkl')
print("Model saved to model.pkl")
