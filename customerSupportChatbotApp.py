from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import string
import random
import re
import datetime

#FastAPI app

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load saved model files
model = joblib.load("chatbot_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
intent_response = joblib.load("responses.pkl")

# Dynamic Business Information
business_info = {
    "company_name": "ShopAtEase",
    "company": "ShopAtEase Pvt Ltd",
    "website": "https://www.shopatease.com",
    "portal": "https://www.shopatease.com/login",
    "support_email": "support@shopatease.com",
    "support_phone": "+91-9876543210",
    "support_hours": "9 AM - 6 PM (Monday to Saturday)",
    "support_team": "Customer Support Team",
    "refund_policy": "Refunds are processed within 5-7 business days.",
    "return_policy": "Products can be returned within 30 days of delivery.",
    "cancellation_policy": "Orders can be cancelled before shipment.",
    "location": "New Delhi, India"
}

# Request format
class UserQuery(BaseModel):
    message: str

# Text cleaning
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

# Dynamic generators
def generate_order_number():
    return "ORD" + str(random.randint(10000, 99999))

def generate_tracking_number():
    return "TRK" + str(random.randint(100000, 999999))

def generate_invoice_number():
    return "INV" + str(random.randint(1000, 9999))

def generate_account_number():
    return "ACC" + str(random.randint(10000, 99999))

def current_date():
    return datetime.date.today().strftime("%d %B %Y")

def current_month():
    return datetime.date.today().strftime("%B")

def current_year():
    return datetime.date.today().strftime("%Y")
def generate_refund_amount():
    return "₹" + str(random.randint(200, 5000))

# Regex patterns for extraction (prefix optional)
info_patterns = {
    "order_number": r"\b(?:ORD)?\d{5}\b",
    "tracking_number": r"\b(?:TRK)?\d{6}\b",
    "invoice_number": r"\b(?:INV)?\d{4}\b",
    "account_number": r"\b(?:ACC)?\d{5}\b"
}

def extract_user_info(text):
    extracted = {}
    for key, pattern in info_patterns.items():
        match = re.search(pattern, text)
        if match:
            num = match.group()
            if key == "order_number" and not num.startswith("ORD"):
                num = "ORD" + num
            elif key == "tracking_number" and not num.startswith("TRK"):
                num = "TRK" + num
            elif key == "invoice_number" and not num.startswith("INV"):
                num = "INV" + num
            elif key == "account_number" and not num.startswith("ACC"):
                num = "ACC" + num
            extracted[key] = num
    return extracted

# Replace ALL dataset placeholders
def replace_placeholders(text):
    replacements = {
        "Account Name": "Premium Customer Account",
        "Account Number": generate_account_number(),
        "Billing": "Billing Section",
        "Billing Category": "General Billing",
        "Cancel Purchase": "Cancel Order",
        "Cancellation Policy": business_info["cancellation_policy"],
        "Client First Name": "Customer",
        "Client Last Name": "User",
        "Client Name": "Valued Customer",
        "Company": business_info["company"],
        "Company Account": "ShopEase Account",
        "Company Name": business_info["company_name"],
        "Confirm Cancellation": "Confirm Cancellation",
        "Refund Amount": generate_refund_amount(),
        "Customer Support Email": business_info["support_email"],
        "Customer Support Hours": business_info["support_hours"],
        "Customer Support Phone Number": business_info["support_phone"],
        "Customer Support Team": business_info["support_team"],
        "Date": current_date(),
        "Date Range": "3-5 business days",
        "Date of the Bill": current_date(),
        "Date of the Invoice": current_date(),
        "Invoice Number": generate_invoice_number(),
        "My Purchases": "My Orders",
        "Online Company Portal Info": business_info["portal"],
        "Online Order Interaction": "Manage Orders",
        "Tracking Number": generate_tracking_number(),
        "Order Number": generate_order_number(),
        "Person Name": "Support Agent",
        "Refund Policy": business_info["refund_policy"],
        "Remove": "Remove Item",
        "Return Policy": business_info["return_policy"],
        "Salutation": "Dear Customer",
        "Settings": "Account Settings",
        "Timeframe": "24-48 hours",
        "Website URL": business_info["website"],
        "Year": current_year(),
        "additional details": "order details",
        "month": current_month(),
        "year": current_year(),
        "Location": business_info["location"]
    }

    for key, value in replacements.items():
        text = re.sub(r"\{\{" + key + r"\}\}", str(value), text)

    return text

# Chatbot logic
def chatbot_reply(user_input, threshold=0.40):
    cleaned = clean_text(user_input)

    # Extract info from user input
    extracted_info = extract_user_info(user_input)

    # Greeting detection
    greetings = ["hi", "hello", "hey", "good morning", "good evening", "good afternoon"]
    if any(greet in cleaned for greet in greetings):
        return random.choice([
            "Hello! How can I assist you today?",
            "Hi there! How can I help you?",
            "Hello! Do you need help with an order, refund, or delivery?",
            "Hey! I'm here to help you with orders, refunds, and delivery questions."
        ])

    # Vectorize input
    vector = vectorizer.transform([cleaned])

    # Prediction confidence
    probabilities = model.predict_proba(vector)
    confidence = max(probabilities[0])
    if confidence < threshold:
        return "I'm not sure I understood your request. Could you please rephrase?"

    # Predict intent
    predicted_intent = model.predict(vector)[0]
    responses = intent_response.get(predicted_intent)

    if responses:
        reply = random.choice(responses)
        # Replace placeholders dynamically
        reply = replace_placeholders(reply)

        # Append extracted info to the reply if found
        if extracted_info:
            info_text = ", ".join([f"{k.replace('_', ' ').title()}: {v}" for k, v in extracted_info.items()])
            reply += f" (I noticed you mentioned: {info_text})"

        return reply

    else:
        return "Sorry, I couldn't understand your request."

# API endpoint
@app.post("/chat")
def chat(query: UserQuery):
    user_message = query.message
    response = chatbot_reply(user_message)
    extracted_info = extract_user_info(user_message)

    return {
        "response": response,
        "extracted_info": extracted_info
    }