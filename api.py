# API Flask : reçoit une question, renvoie la réponse et ses sources
from flask import Flask, jsonify, request
from flask_cors import CORS

from rag import answer, build_index

app = Flask(__name__)
CORS(app)

store = build_index()


# Route appelée par React
@app.post("/ask")
def ask():
    question = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not question:
        return jsonify(error="Question vide."), 400
    try:
        text, sources = answer(store, question)
    except Exception as e:
        app.logger.exception(e)
        return jsonify(error="Le service ne répond pas. Réessayez dans un instant."), 503
    keys = ("chunk_id", "fichier", "section", "extrait")
    return jsonify(answer=text, sources=[{k: s[k] for k in keys} for s in sources])


if __name__ == "__main__":
    app.run(port=5000)
