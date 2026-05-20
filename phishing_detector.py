import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
data = pd.read_csv("sample_emails.csv")

# Features and labels
X = data["text"]
y = data["label"]

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.3,
    random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred, labels=["phishing", "safe"])

print("=== Phishing Email Detection Model ===")
print()
print("Accuracy: {:.2f}%".format(accuracy * 100))
print()
print("Confusion Matrix:")
print(cm)
print()

# Test custom email
email = input("Enter an email message to test: ")

email_vector = vectorizer.transform([email])
prediction = model.predict(email_vector)[0]

if prediction == "phishing":
    print("\nPrediction: Phishing")
else:
    print("\nPrediction: Safe")
