import pandas as pd
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib
import random

# Load dataset
df = pd.read_csv("Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv")

# data cleaning and preprocessing
df = df[["instruction", "intent", "response"]]
df = df.dropna()
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

df["instruction"] = df["instruction"].apply(clean_text)

print("Dataset size:", df.shape)
print("Unique intents:", df["intent"].nunique())
print(df.head())

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    df["instruction"],
    df["intent"],
    test_size=0.2,
    random_state=42,
    stratify=df["intent"] 
)

# Convert text to vectors
vectorizer = TfidfVectorizer(max_features=5000)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# training the model
model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)

# Evaluation
y_pred = model.predict(X_test_vec)
print("Test Accuracy:", model.score(X_test_vec, y_test))
print(classification_report(y_test, y_pred))

#mapping intent to response
intent_response = df.groupby("intent")["response"].apply(list).to_dict()


def chatbot_reply(user_input, threshold=0.60):
    cleaned = clean_text(user_input)
    vector = vectorizer.transform([cleaned])

    probabilities = model.predict_proba(vector)
    confidence = max(probabilities[0])

    # If confidence is low
    if confidence < threshold:
        return "I'm not sure I understood your request. Could you please rephrase?"

    predicted_intent = model.predict(vector)[0]

    responses = intent_response.get(predicted_intent)

    if responses:
        return random.choice(responses)   # 🔥 Random response
    else:
        return "Sorry, I couldn't understand your request."
    
# Test
print(chatbot_reply("I want to cancel my order"))
print(chatbot_reply("I want to cancel my order"))
print(chatbot_reply("Where is my package?"))

# saving the model
joblib.dump(model, "chatbot_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(intent_response, "responses.pkl")