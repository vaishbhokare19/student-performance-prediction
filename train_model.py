
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Generate sample student dataset
np.random.seed(42)

n = 500

study_hours = np.random.uniform(0.5, 10, n)
attendance = np.random.uniform(40, 100, n)
previous_score = np.random.uniform(20, 100, n)
assignments = np.random.uniform(30, 100, n)
sleep_hours = np.random.uniform(4, 10, n)

# Create a performance score for demonstration
score = (
    study_hours * 5
    + attendance * 0.25
    + previous_score * 0.30
    + assignments * 0.15
    + sleep_hours * 1.5
    + np.random.normal(0, 10, n)
)

# Pass = 1, Fail = 0
result = (score >= 55).astype(int)

# 2. Create DataFrame
data = pd.DataFrame({
    "Study_Hours": study_hours,
    "Attendance": attendance,
    "Previous_Score": previous_score,
    "Assignments": assignments,
    "Sleep_Hours": sleep_hours,
    "Result": result
})

# Save dataset
data.to_csv("student_data.csv", index=False)

print("Dataset created successfully!")
print(data.head())

# 3. Separate input and output
X = data.drop("Result", axis=1)
y = data["Result"]

# 4. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Train Decision Tree model
model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

model.fit(X_train, y_train)

# 6. Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# 7. Save trained model and accuracy
joblib.dump(
    {"model": model, "accuracy": accuracy},
    "student_model.pkl"
)

print("\nModel saved successfully!")
