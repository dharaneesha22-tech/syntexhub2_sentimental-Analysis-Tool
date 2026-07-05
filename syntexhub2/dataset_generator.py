import pandas as pd
import random

positive_reviews = [
    "Excellent product with amazing quality",
    "Loved this product",
    "Highly recommended",
    "Worth every penny",
    "Fantastic experience",
    "Very satisfied",
    "Excellent customer service",
    "Fast delivery",
    "Amazing packaging",
    "Five star quality",
    "Perfect purchase",
    "Outstanding performance",
    "Very useful",
    "Great value for money",
    "Best product ever",
    "Superb quality",
    "Works perfectly",
    "Really impressive",
    "Absolutely fantastic",
    "Very happy with this purchase"
]

negative_reviews = [
    "Worst product ever",
    "Poor quality",
    "Waste of money",
    "Very disappointed",
    "Terrible experience",
    "Not recommended",
    "Bad packaging",
    "Late delivery",
    "Cheap quality",
    "Broken product",
    "Very poor customer service",
    "Stopped working",
    "Completely useless",
    "Low quality material",
    "Awful experience",
    "Fake product",
    "Not worth buying",
    "Extremely disappointed",
    "Very frustrating",
    "Bad experience"
]

reviews = []
sentiments = []

for i in range(500):
    reviews.append(random.choice(positive_reviews))
    sentiments.append("Positive")

for i in range(500):
    reviews.append(random.choice(negative_reviews))
    sentiments.append("Negative")

df = pd.DataFrame({
    "Review": reviews,
    "Sentiment": sentiments
})

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv("sentiment_dataset.csv", index=False)

print("=" * 50)
print("Dataset Generated Successfully")
print("Total Records :", len(df))
print("=" * 50)

print(df.head())