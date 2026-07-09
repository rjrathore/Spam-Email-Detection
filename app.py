from flask import Flask, render_template, request
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Uncomment only once if stopwords are not downloaded
# nltk.download("stopwords")

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9 ]', ' ', text)
    words = text.split()

    cleaned_words = []
    for word in words:
        if word not in stopwords.words("english"):
            cleaned_words.append(ps.stem(word))

    return " ".join(cleaned_words)

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""

    if request.method == "POST":
        email = request.form["email"]

        email = transform_text(email)
        email_vector = vectorizer.transform([email])

        prediction = model.predict(email_vector)

        if prediction[0] == 1:
            result = "🚨 Spam Email"
        else:
            result = "✅ Not Spam"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)