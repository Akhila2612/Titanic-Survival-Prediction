import pandas as pd

df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")


# Fix Age
df["Age"] = df["Age"].fillna(df["Age"].median())

# Drop Cabin
df = df.drop("Cabin", axis=1)

# Fix Embarked
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

print("Missing Values After Cleaning:\n")
print(df.isnull().sum())

# Convert categorical columns to numbers
df = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True)

print("\nColumns After Encoding:\n")
print(df.columns)

# Drop unnecessary columns
df = df.drop(["Name", "Ticket", "PassengerId"], axis=1)

print("\nFinal Columns:\n")
print(df.columns)

# Separate features and target
X = df.drop("Survived", axis=1)
y = df["Survived"]

print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)

from sklearn.model_selection import train_test_split

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

from sklearn.linear_model import LogisticRegression

# Create model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train, y_train)

print("\nModel training completed.")

# -------------------
# CLEAN TEST DATA
# -------------------

# Fill Age with median
test_df["Age"] = test_df["Age"].fillna(test_df["Age"].median())

# Fill Fare (test set has missing Fare sometimes)
test_df["Fare"] = test_df["Fare"].fillna(test_df["Fare"].median())

# Fill Embarked if needed
test_df["Embarked"] = test_df["Embarked"].fillna(test_df["Embarked"].mode()[0])

# Drop Cabin
test_df.drop("Cabin", axis=1, inplace=True)

# Encode categorical variables
test_df = pd.get_dummies(test_df, columns=["Sex", "Embarked"], drop_first=True)

# Drop unused columns
test_df.drop(["PassengerId", "Name", "Ticket"], axis=1, inplace=True)

print("\nTest Data Columns:")
print(test_df.columns)


from sklearn.metrics import accuracy_score

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n")
print(cm)

from sklearn.metrics import classification_report

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

import numpy as np

# Example passenger:
# Pclass=3, Age=22, SibSp=1, Parch=0, Fare=7.25,
# Sex_male=1, Embarked_Q=0, Embarked_S=1

new_passenger = np.array([[3, 22, 1, 0, 7.25, 1, 0, 1]])

prediction = model.predict(new_passenger)
probability = model.predict_proba(new_passenger)

print("\nPrediction:", prediction)
print("Probability:", probability)


print("\nPrediction for new passenger:", prediction)

# -------------------
# PREDICT ON KAGGLE TEST SET
# -------------------

test_predictions = model.predict(test_df)

# Load original test.csv again to get PassengerId
original_test = pd.read_csv("test.csv")

submission = pd.DataFrame({
    "PassengerId": original_test["PassengerId"],
    "Survived": test_predictions
})

submission.to_csv("submission.csv", index=False)

print("\nSubmission file created successfully!")

