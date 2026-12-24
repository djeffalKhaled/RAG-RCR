# Étape 3 : répondre à partir des passages trouvés, avec les sources
import os
import re

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from index import build_index, search
from load_corpus import ROOT

load_dotenv(ROOT / ".env")
# ChatOpenAI appelle Gemini grâce à BASE_URL ; temperature=0 : réponses plus stables
llm = ChatOpenAI(
    model=os.environ["MODEL"],
    api_key=os.environ["API_KEY"],
    base_url=os.getenv("BASE_URL") or None,
    temperature=0,
)

REFUS = "Information non disponible dans les documents fournis."

REGLES = f"""Tu es l'assistant documentaire de l'Université X.
- Réponds en français, uniquement à partir des passages fournis.
- Après chaque information, cite l'identifiant du passage, par exemple [DOC-002-1].
- Une note de service datée qui fait une exception l'emporte sur la règle générale.
- Si les passages ne permettent pas de répondre, écris exactement : {REFUS}"""


# Chaîne LangChain : prompt -> LLM -> texte
prompt = ChatPromptTemplate.from_messages([
    ("system", REGLES),
    ("human", "Passages :\n{passages}\n\nQuestion : {question}"),
])
chain = prompt | llm | StrOutputParser()


# Met les passages trouvés sous forme de texte pour le prompt
def format_passages(hits):
    return "\n\n".join(
        f"[{h['chunk_id']}] {h['titre']} - {h['section']} ({h['date_publication']})\n{h['extrait']}"
        for h in hits
    )


# Recherche les passages, lance la chaîne et garde les sources citées
def answer(store, question):
    hits = search(store, question)
    text = chain.invoke({"passages": format_passages(hits), "question": question}).strip()
    sources = [h for h in hits if h["chunk_id"] in re.findall(r"DOC-\d{3}-\d+", text)]
    # refus, ou réponse sans source valide : on n'affiche pas de réponse inventée
    if REFUS.rstrip(".") in text or not sources:
        return REFUS, []
    return text, sources


if __name__ == "__main__":
    store = build_index()
    while question := input("\nQuestion (Entrée pour quitter) : ").strip():
        text, sources = answer(store, question)
        print(f"\n{text}")
        for s in sources:
            print(f"\n[{s['chunk_id']}] {s['fichier']}, section « {s['section']} »")
            print(f"  {s['extrait']}")