import pandas as pd
import pickle
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -------------------------
# Load Dataset
# -------------------------

df = pd.read_csv("sentiment_dataset.csv")

# -------------------------
# Text Cleaning
# -------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

df["Review"] = df["Review"].apply(clean_text)

# -------------------------
# Features & Labels
# -------------------------

X = df["Review"]
y = df["Sentiment"]

# -------------------------
# TF-IDF Vectorization
# -------------------------

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(X)

# -------------------------
# Train Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------
# Model
# -------------------------

model = LogisticRegression()

model.fit(X_train, y_train)

# -------------------------
# Prediction
# -------------------------

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("="*40)
print("Accuracy :", round(accuracy*100,2),"%")
print("="*40)

print(classification_report(y_test,prediction))

# -------------------------
# Save Model
# -------------------------

with open("model.pkl","wb") as file:
    pickle.dump(model,file)

with open("vectorizer.pkl","wb") as file:
    pickle.dump(vectorizer,file)

print("Model Saved Successfully")
print("Vectorizer Saved Successfully")