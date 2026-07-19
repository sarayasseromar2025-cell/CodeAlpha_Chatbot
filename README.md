# CodeAlpha - AI Chatbot

## 📌 Overview
A retrieval-based AI chatbot built with Flask and scikit-learn. It matches user queries against a set of predefined intents using TF-IDF vectorization and cosine similarity, then returns the most relevant response through a web-based chat interface.

## 🛠 Tech Stack
- Python 3
- Flask
- scikit-learn (TF-IDF + cosine similarity)
- HTML/CSS/JavaScript (frontend chat UI)

## ⚙ How It Works
1. A set of intents (`intents.json`) defines categories of user queries (greetings, hours, pricing, etc.), each with example patterns and possible responses.
2. All example patterns are vectorized using **TF-IDF** (Term Frequency-Inverse Document Frequency), which converts text into numeric vectors weighted by word importance.
3. When a user sends a message, it's vectorized the same way and compared against all known patterns using **cosine similarity**.
4. The intent with the highest similarity score is selected, and a random response from that intent is returned.
5. If the highest similarity score is below a confidence threshold (0.3), the bot returns a fallback "I don't understand" response instead of guessing incorrectly.

## 🚀 How to Run
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

Then open your browser to:http://127.0.0.1:5002
## 📡 API Endpoint

### POST /chat
**Request body:**
```json
{
  "message": "What are your hours?"
}
```

**Response:**
```json
{
  "response": "We're open Sunday to Thursday, 9 AM to 6 PM.",
  "matched_intent": "hours",
  "confidence": 0.87
}
```

## 🎯 Design Notes
- Retrieval-based approach was chosen over generative (LLM-based) for reliability, fast local response times, and no dependency on external APIs.
- Confidence threshold prevents the bot from confidently answering with an unrelated response when it doesn't actually recognize the query — reducing false positives in intent matching.
- Intents can easily be expanded by adding new entries to `intents.json` without changing any code.

## 👩‍💻 Author
Sara Khatib — Computer Systems Engineering, Cybersecurity

# CodeAlpha_Chatbot
