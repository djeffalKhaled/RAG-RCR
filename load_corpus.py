# etape 1 : charger le corpus, le découper par section, ajouter les métadonnées.
import csv
import re
from pathlib import Path

# Racine du projet : elle contient documents/ et data/
ROOT = Path(__file__).parent
DATA = ROOT / "data"


def read_text(path):
    raw = path.read_bytes()
    is_utf16 = raw.startswith((b"\xff\xfe", b"\xfe\xff"))
    return raw.decode("utf-16" if is_utf16 else "utf-8-sig").replace("\r\n", "\n")


def load_chunks():
    chunks = []
    for meta in csv.DictReader(read_text(DATA / "metadata.csv").splitlines()):
        text = read_text(ROOT / meta["fichier"])
        parts = re.split(r"^## +", text, flags=re.MULTILINE)
        for i, part in enumerate(parts[1:], start=1):
            section, _, body = part.partition("\n")
            chunks.append({
                **meta,
                "chunk_id": f"{meta['document_id']}-{i}",
                "section": section.strip(),
                "extrait": body.strip(),
                "texte": f"{meta['titre']} - {section.strip()}\n{body.strip()}",
            })
    return chunks


def load_questions():
    rows = []
    for line in read_text(DATA / "questions_test.csv").splitlines():
        line = line.strip().rstrip(";")
        if not line:
            continue
        row = next(csv.reader([line]))
        if len(row) == 1:
            row = next(csv.reader([row[0]]))
        rows.append(row)
    header, *data = rows
    return [dict(zip(header, r, strict=True)) for r in data]


if __name__ == "__main__":
    chunks = load_chunks()
    for c in chunks:
        print(f"[{c['chunk_id']}] {c['fichier']} | {c['section']} ({len(c['extrait'])} car.)")
        print(f"    {c['extrait']}\n")
    questions = load_questions()
    print(f"{len(chunks)} passages, {len(questions)} questions")
    for q in questions:
        print(q["question_id"], q["type"], q["source_attendue"] or "-", q["question"])