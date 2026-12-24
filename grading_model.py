# Étape 5 : faire noter les réponses de resultats.csv par Gemini
import csv
import os
import re
import time
from collections import Counter

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from load_corpus import ROOT, load_chunks

load_dotenv(ROOT / ".env")
judge = ChatOpenAI(
    model=os.environ["MODEL"],
    api_key=os.environ["API_KEY"],
    base_url=os.getenv("BASE_URL") or None,
    temperature=0,
    max_retries=5,  # réessaie si l'API est saturée
)

GRADES = "Correct|Partiel|Faux|Refus"

RULES = """Tu corriges les réponses de deux assistants. Les documents font foi,
même s'ils contredisent la réponse attendue. Juge le sens, pas la formulation.
- Correct : réponse juste, ou refus d'une question hors sujet.
- Partiel : juste mais il manque un élément important.
- Faux : information fausse ou absente des documents présentée comme vraie.
- Refus : ne répond pas alors que la réponse est dans les documents.
Réponds sur une seule ligne avec deux notes séparées par ";" (A puis B)."""


# Demande à Gemini les deux notes d'une question
def grade(row, documents):
    message = (
        f"Documents :\n{documents}\n\nQuestion ({row['type']}) : {row['question']}\n"
        f"Réponse attendue : {row['reponse_attendue']}\n\n"
        f"Réponse A :\n{row['llm_seul']}\n\nRéponse B :\n{row['rag']}"
    )
    text = judge.invoke([("system", RULES), ("human", message)]).text
    found = re.findall(GRADES, text, flags=re.IGNORECASE)
    if len(found) != 2:
        return "A VERIFIER", "A VERIFIER"
    return found[0].capitalize(), found[1].capitalize()


# Lit le CSV, même s'il a été réenregistré par Excel
def read_results():
    raw = (ROOT / "resultats.csv").read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    return list(csv.DictReader(text.splitlines(keepends=True), delimiter=";"))


if __name__ == "__main__":
    documents = "\n\n".join(c["texte"] for c in load_chunks())
    rows = read_results()
    for row in rows:
        row["note_llm_seul"], row["note_rag"] = grade(row, documents)
        print(row["question_id"], row["note_llm_seul"], row["note_rag"])
        time.sleep(3)  # respecte la limite gratuite

    with open(ROOT / "resultats_notes.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, rows[0].keys(), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    # Totaux à mettre dans le rapport
    for column in ("note_llm_seul", "note_rag"):
        print(column, dict(Counter(r[column] for r in rows)))