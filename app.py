from flask import Flask, request, jsonify, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json
import random

app = Flask(__name__)

# --- Load intents data ---
with open('intents.json', 'r') as f:
    intents_data = json.load(f)

# --- Build a flat list of (pattern, tag) pairs for training the vectorizer ---
patterns = []
tags = []

for intent in intents_data['intents']:
    for pattern in intent['patterns']:
        patterns.append(pattern)
        tags.append(intent['tag'])

# --- Vectorize all known patterns using TF-IDF ---
vectorizer = TfidfVectorizer()
pattern_vectors = vectorizer.fit_transform(patterns)

# --- Similarity threshold: below this, we consider it "unknown" ---
CONFIDENCE_THRESHOLD = 0.3

def get_response(user_message):
    # Transform the user's message into the same TF-IDF space
    user_vector = vectorizer.transform([user_message])

    # Compare against all known patterns
    similarities = cosine_similarity(user_vector, pattern_vectors)[0]

    # Find the best match
    best_match_index = similarities.argmax()
    best_score = similarities[best_match_index]

    if best_score < CONFIDENCE_THRESHOLD:
        return "I'm sorry, I don't understand that. Could you rephrase, or contact support@example.com for help?", None, best_score

    matched_tag = tags[best_match_index]

    # Find the intent object matching this tag and pick a random response
    for intent in intents_data['intents']:
        if intent['tag'] == matched_tag:
            response = random.choice(intent['responses'])
            return response, matched_tag, best_score

# --- Route: Serve the chat interface ---
@app.route('/')
def home():
    return render_template('index.html')

# --- Route: Chat API endpoint ---
@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_message = data.get('message', '').strip()

    if not user_message:
        return jsonify({"error": "message is required"}), 400

    response, matched_tag, score = get_response(user_message)

    return jsonify({
        "response": response,
        "matched_intent": matched_tag,
        "confidence": round(float(score), 2)
    }), 200

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5002)

