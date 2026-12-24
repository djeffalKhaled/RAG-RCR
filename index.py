# Étape 2 : vectoriser les passages, les indexer et tester la recherche (LangChain)
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from load_corpus import ROOT, load_chunks, load_questions

# Modèle d'embeddings (e5 exige "passage: " ou "query: ")
embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-small",
    encode_kwargs={"prompt": "passage: ", "normalize_embeddings": True},
    query_encode_kwargs={"prompt": "query: ", "normalize_embeddings": True},
)


# Transforme chaque passage en Document LangChain et l'enregistre dans Chroma
def build_index():
    docs = [
        Document(
            page_content=c["texte"],
            metadata={k: c[k] for k in (
                "chunk_id", "document_id", "titre", "section",
                "fichier", "date_publication", "extrait")},
        )
        for c in load_chunks()
    ]
    return Chroma.from_documents(
        docs,
        embeddings,
        ids=[d.metadata["chunk_id"] for d in docs],
        collection_name="corpus_langchain",
        persist_directory=str(ROOT / "chroma_db"),
        collection_metadata={"hnsw:space": "cosine"},
    )


# Renvoie les k passages les plus proches de la question
def search(store, question, k=6):
    return [
        {**doc.metadata, "score": 1 - distance}  # score : 1 = très proche
        for doc, distance in store.similarity_search_with_score(question, k=k)
    ]


if __name__ == "__main__":
    store = build_index()
    for q in load_questions():
        hits = search(store, q["question"])
        expected = q["source_attendue"]
        if expected:
            status = "OK " if expected in [h["document_id"] for h in hits] else "RATÉ"
        else:
            status = "HS "  # hors sujet : on regarde seulement le score
        print(f"\n{status} {q['question_id']} {q['question']}")
        for h in hits:
            print(f"   {h['score']:.3f}  {h['document_id']}  {h['section']}")