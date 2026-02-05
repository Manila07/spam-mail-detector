import pickle


def load_model(filename):
    with open(filename, "rb") as f:
        model, vectorizer = pickle.load(f)
    return model, vectorizer


def predict_message(model, vectorizer, message):
    message = message.lower()
    features = vectorizer.transform([message])
    prediction = model.predict(features)[0]
    return prediction


def main():
    model, vectorizer = load_model("model.pkl")

    user_input = input("Enter a message: ")
    result = predict_message(model, vectorizer, user_input)

    print("Prediction:", result)


if __name__ == "__main__":
    main()