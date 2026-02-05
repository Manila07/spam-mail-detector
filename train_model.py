import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, f1_score

def load_data(path):
    df = pd.read_csv(path, encoding="latin-1")
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    return df

def clean_text(text_column):
    return text_column.str.lower()

def create_features(text_data):
    tfidf = TfidfVectorizer()
    features = tfidf.fit_transform(text_data)
    return tfidf, features

def train_model(X_train, y_train):
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    prec = precision_score(y_test, predictions, pos_label="spam")
    f1 = f1_score(y_test, predictions, pos_label="spam")

    print("Accuracy:", acc)
    print("Precision:", prec)
    print("F1 Score:", f1)

def save_model(model, vectorizer, filename):
    with open(filename, "wb") as f:
        pickle.dump((model, vectorizer), f)
        
def main():
    data = load_data("data/spam.csv")

    data["message"] = clean_text(data["message"])

    vectorizer, features = create_features(data["message"])

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        data["label"],
        test_size=0.2,
        random_state=42
    )

    model = train_model(X_train, y_train)

    evaluate_model(model, X_test, y_test)

    save_model(model, vectorizer, "model.pkl")


if __name__ == "__main__":
    main()