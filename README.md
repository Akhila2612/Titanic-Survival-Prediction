Titanic Survival Prediction (Machine Learning)
Project Overview

This project predicts whether a passenger survived the Titanic disaster using Machine Learning.
The model was built using Logistic Regression and evaluated using accuracy, confusion matrix, and classification report.

Dataset

Source: Kaggle Titanic Competition

Training data size: 891 passengers

Features used: Pclass, Age, SibSp, Parch, Fare, Sex, Embarked

Data Preprocessing

Handled missing values (Age, Fare, Embarked)

Dropped irrelevant columns (Cabin, Ticket, Name)

Encoded categorical variables using one-hot encoding

Train-test split (80-20)

Model

Algorithm: Logistic Regression

Accuracy (local validation): 81%

Kaggle Public Score: 0.76315

Technologies Used

Python

Pandas

NumPy

Scikit-learn

How to Run:
pip install -r requirements.txt
python main.py
