from collections import defaultdict

data = [
    ["Peak", "Rainy", "High", "Yes"],
    ["Peak", "Clear", "High", "Yes"],
    ["OffPeak", "Clear", "High", "Yes"],
    ["OffPeak", "Clear", "Low", "No"],
    ["OffPeak", "Rainy", "Medium", "No"]
]

# Prior probabilities
labels = [row[-1] for row in data]
total = len(labels)

prior = {
    "Yes": labels.count("Yes") / total,
    "No": labels.count("No") / total
}

# Conditional probabilities
def conditional_prob(feature_index, value, label):
    subset = [row for row in data if row[-1] == label]
    count = sum(1 for row in subset if row[feature_index] == value)
    return count / len(subset)

# Prediction
def naive_bayes(sample):
    probs = {}
    for label in ["Yes", "No"]:
        prob = prior[label]
        for i in range(len(sample)):
            prob *= conditional_prob(i, sample[i], label)
        probs[label] = prob
    
    print("Probability Yes:", probs["Yes"])
    print("Probability No:", probs["No"])
    
    return max(probs, key=probs.get)

# Test
test_sample = ["OffPeak", "Rainy", "High"]
print("Predicted Congestion (Naive Bayes):", naive_bayes(test_sample))
