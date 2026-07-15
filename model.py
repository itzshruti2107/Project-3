import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

from utils import preprocess_text


def train_model():
    # Load Dataset
    data = pd.read_csv("news_data.csv")

    # Remove missing values
    data = data.dropna()

    # Keep only REAL and FAKE labels
    data = data[data["label"].isin(["REAL", "FAKE"])]

    # Text Preprocessing
    data["text"] = data["text"].apply(preprocess_text)

    # Features & Labels
    X = data["text"]
    y = data["label"]

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(X)

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Model Training
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # Accuracy
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

    # Save Model
    joblib.dump(model, "models/fake_news_model.pkl")
    joblib.dump(vectorizer, "models/vectorizer.pkl")

    return model, vectorizer


def predict_news(news, model, vectorizer):
    news = preprocess_text(news)

    news_vector = vectorizer.transform([news])

    prediction = model.predict(news_vector)[0]
    confidence = model.predict_proba(news_vector).max() * 100

    print("\nPrediction :", prediction)
    print(f"Confidence : {confidence:.2f}%")