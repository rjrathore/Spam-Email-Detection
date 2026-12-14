# Spam Email Detection

A Flask-based spam email detector using TF-IDF and a Multinomial Naive Bayes model.

## Features

- Detects whether entered text is spam or not spam
- Cleans text by removing stopwords, symbols, and common word endings
- Provides a browser-based interface and command-line prediction

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

## Run the Web App

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in a browser.

## Run from the Terminal

```powershell
python predict.py
```

## Project Files

- `model.ipynb` - loads data, preprocesses text, trains the model, and saves the artifacts
- `app.py` - Flask web application
- `predict.py` - command-line prediction program
- `models/spam_model.pkl` - trained spam classification model
- `models/vectorizer.pkl` - fitted TF-IDF vectorizer
- `mail_data.csv` - training dataset
