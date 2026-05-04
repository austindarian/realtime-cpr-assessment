# -*- coding: utf-8 -*-
"""
Created on Mon Mar  9 13:39:34 2026

@author: austi
"""


#Load the dataset
import numpy as np

X = np.load("features.npy")
y = np.load("labels.npy")

print("Features shape:", X.shape)
print("Labels shape:", y.shape)

#Split the dataset

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

#Train a classifier

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100)

model.fit(X_train, y_train)

#Evaluate

from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("Predictions:", y_pred)
print("Actual:", y_test)


#Save trained model

import joblib

joblib.dump(model, "cpr_model.pkl")