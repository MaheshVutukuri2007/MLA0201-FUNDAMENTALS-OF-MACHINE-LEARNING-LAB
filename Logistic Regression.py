from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import numpy as np

data = [
    ["Peak", "Rainy", "High", "Yes"],
    ["Peak", "Clear", "High", "Yes"],
    ["OffPeak", "Clear", "High", "Yes"],
    ["OffPeak", "Clear", "Low", "No"],
    ["OffPeak", "Rainy", "Medium", "No"]
]

X = [row[:-1] for row in data]
y = [row[-1] for row in data]

# Encode categorical data
encoders = [LabelEncoder() for _ in range(3)]

for i in range(3):
    column = [row[i] for row in X]
    encoders[i].fit(column)
    for j in range(len(X)):
        X[j][i] = encoders[i].transform([X[j][i]])[0]

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

X = np.array(X)
y = np.array(y)

# Train model
model = LogisticRegression()
model.fit(X, y)

# Test sample
test_sample = ["OffPeak", "Rainy", "High"]

for i in range(3):
    test_sample[i] = encoders[i].transform([test_sample[i]])[0]

test_sample = np.array(test_sample).reshape(1, -1)

prob = model.predict_proba(test_sample)
prediction = model.predict(test_sample)

print("Predicted Probability:", prob)
print("Predicted Congestion (Logistic):",
      label_encoder.inverse_transform(prediction)[0])
