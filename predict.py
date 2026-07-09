import joblib
import re 
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

ps = PorterStemmer()

def transform_text(text):
    
    #Lowercase
    text = text.lower()
    
    # keep only letters and numbers
    text = re.sub('[^a-zA-Z0-9]', ' ', text)
    
    words = text.split()
    
    cleaned_words = []
    
    for word in words:
        if word not in stopwords.words("english"):
            cleaned_words.append(ps.stem(word))
            
    return " ".join(cleaned_words)



#Load model and vectorizer
model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Take input
email = input("Enter Email :")

# Preprocess
email = transform_text(email)

# Convrt to TF-IDF
email_vector = vectorizer.transform([email])

# Predict
prediction = model.predict(email_vector)

if prediction[0] == 1:
    print("Spam Email")
else:
    print("Not Spam")