import math
from collections import Counter

# Dataset
data = [
    ["Peak", "Rainy", "High", "Yes"],
    ["Peak", "Clear", "High", "Yes"],
    ["OffPeak", "Clear", "High", "Yes"],
    ["OffPeak", "Clear", "Low", "No"],
    ["OffPeak", "Rainy", "Medium", "No"]
]

features = ["TimeOfDay", "Weather", "VehicleCount"]

# Entropy Calculation
def entropy(data):
    labels = [row[-1] for row in data]
    total = len(labels)
    counts = Counter(labels)
    ent = 0
    for count in counts.values():
        p = count / total
        ent -= p * math.log2(p)
    return ent

# Information Gain
def info_gain(data, feature_index):
    total_entropy = entropy(data)
    values = set([row[feature_index] for row in data])
    weighted_entropy = 0
    
    for value in values:
        subset = [row for row in data if row[feature_index] == value]
        weighted_entropy += (len(subset)/len(data)) * entropy(subset)
    
    return total_entropy - weighted_entropy

# Find best feature
for i in range(len(features)):
    print(f"Information Gain of {features[i]}:", info_gain(data, i))

# Simple classification rule (based on best gain manually observed)
def classify(sample):
    if sample[2] == "High":
        return "Yes"
    else:
        return "No"

# Test
test_sample = ["OffPeak", "Rainy", "High"]
print("Predicted Congestion (ID3):", classify(test_sample))
