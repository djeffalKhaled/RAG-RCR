# Étape 4 : comparer le LLM seul et le système RAG sur les questions de test
import csv
import os
import time

from openai import InternalServerError, RateLimitError

from index import build_index
from load_corpus import ROOT, load_questions
from rag import REFUS, answer, llm

PAUSE = 3  # secondes entre deux appels, pour respecter la limite gratuite

# Questions hors sujet ajoutées pour mieux tester le refus
EXTRA = [
    "Quel est le prix d'une chambre universitaire ?",
    "Qui est le recteur de l'université ?",
    "Quels sont les frais d'inscription ?",
]


# Pose la question au LLM sans aucun document
def ask_llm_alone(question):
    return llm.invoke(f"Question sur l'Université X : {question}").text.strip()


# Attend, appelle la fonction, et réessaie si l'API est saturée
def call_api(function, *args):
    for wait in (5, 15, 30):  # attentes de plus en plus longues
        time.sleep(PAUSE)
        try:
            return function(*args)
        except (RateLimitError, InternalServerError):
            print(f"   API indisponible, nouvel essai dans {wait} s...")
            time.sleep(wait)
    return function(*args)


if __name__ == "__main__":
    llm.root_client.models.retrieve(os.environ["MODEL"])  # erreur immédiate si le modèle n'existe pas
    store = build_index()
    questions = load_questions() + [
        {"question_id": f"X{i:02}", "question": q, "reponse_attendue": REFUS,
         "source_attendue": "", "type": "hors_sujet"}
        for i, q in enumerate(EXTRA, start=1)
    ]
    columns = ["question_id", "type", "question", "reponse_attendue", "source_attendue",
               "llm_seul", "rag", "sources_rag", "controle_auto", "note_llm_seul", "note_rag"]

    # utf-8-sig et ";" pour ouvrir le fichier directement dans Excel en français
    with open(ROOT / "resultats.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, columns, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        for q in questions:
            print(q["question_id"], q["question"])
            alone = call_api(ask_llm_alone, q["question"])
            text, sources = call_api(answer, store, q["question"])
            expected = q["source_attendue"]
            # hors sujet : il faut un refus ; sinon le bon document doit être cité
            if expected:
                ok = expected in [s["document_id"] for s in sources]
            else:
                ok = text == REFUS
            writer.writerow({
                **q,
                "llm_seul": alone,
                "rag": text,
                "sources_rag": ", ".join(s["chunk_id"] for s in sources),
                "controle_auto": "OK" if ok else "A VERIFIER",
            })
            f.flush()  # garde les résultats déjà obtenus en cas d'erreur
    print("Terminé : resultats.csv")