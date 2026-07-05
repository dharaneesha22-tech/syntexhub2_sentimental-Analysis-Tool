from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)

# -------------------------
# Load Model
# -------------------------

model = pickle.load(open("model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

# -------------------------
# Text Cleaning
# -------------------------

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]','',text)
    return text

# -------------------------
# Home
# -------------------------

@app.route("/")
def home():
    return render_template("index.html")

# -------------------------
# Prediction
# -------------------------

@app.route("/predict",methods=["POST"])
def predict():

    review = request.form["review"]

    cleaned = clean_text(review)

    vector = vectorizer.transform([cleaned])

    result = model.predict(vector)[0]

    if result=="Positive":
        prediction="😊 Positive Review"
    else:
        prediction="😞 Negative Review"

    return render_template(
        "index.html",
        prediction=prediction,
        review=review
    )

# -------------------------
# Run
# -------------------------

if __name__=="__main__":
    app.run(debug=True)