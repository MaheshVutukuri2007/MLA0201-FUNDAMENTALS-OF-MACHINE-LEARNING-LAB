import math

# Encode categorical data
encoding = {
    "Peak": 1, "OffPeak": 0,
    "Rainy": 1, "Clear": 0,
    "High": 2, "Medium": 1, "Low": 0,
    "Yes": 1, "No": 0
}

data = [
    ["Peak", "Rainy", "High", "Yes"],
    ["Peak", "Clear", "High", "Yes"],
    ["OffPeak", "Clear", "High", "Yes"],
    ["OffPeak", "Clear", "Low", "No"],
    ["OffPeak", "Rainy", "Medium", "No"]
]

# Convert to numeric
numeric_data = []
for row in data:
    numeric_data.append([encoding[val] for val in row])

# Euclidean distance
def distance(p1, p2):
    return math.sqrt(sum((p1[i] - p2[i])**2 for i in range(len(p1))))

# KNN classification
def knn(test, k=3):
    distances = []
    for row in numeric_data:
        dist = distance(test, row[:-1])
        distances.append((dist, row[-1]))
    
    distances.sort()
    neighbors = distances[:k]
    
    votes = sum([neighbor[1] for neighbor in neighbors])
    return 1 if votes > k/2 else 0

# Test sample
test_sample = ["OffPeak", "Rainy", "High"]
test_numeric = [encoding[val] for val in test_sample]

result = knn(test_numeric)
print("Predicted Congestion (KNN):", "Yes" if result == 1 else "No")
