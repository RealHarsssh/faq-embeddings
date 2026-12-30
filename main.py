"""CLI: python main.py {search,classify,related,outliers} ..."""
import argparse
import json
from pathlib import Path

from classifier import CATEGORIES, classify
from embedder import Embedder
from search import recommend, top_k

DATA_FILE = Path(__file__).parent / "data" / "faqs.json"


def load_faqs(path: Path) -> list[dict]:
    try:
        faqs = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise SystemExit(f"Could not load {path}: {err}")
    if not faqs or any("question" not in f or "answer" not in f for f in faqs):
        raise SystemExit("Data must be a non-empty list of {question, answer} objects.")
    return faqs


def main() -> None:
    parser = argparse.ArgumentParser(description="FAQ semantic search and classifier")
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("search", help="find FAQs by meaning")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=3)

    p = sub.add_parser("classify", help="categorise any text (no training)")
    p.add_argument("text")
    p.add_argument("--threshold", type=float, default=0.2)

    p = sub.add_parser("related", help="recommend FAQs similar to one FAQ")
    p.add_argument("number", type=int, help="position in the file, starting at 1")

    sub.add_parser("outliers", help="FAQs least like any other (anomaly detection)")

    args = parser.parse_args()
    faqs = load_faqs(args.data)
    embedder = Embedder()

    if args.command == "classify":
        labels = list(CATEGORIES)
        label_vecs = embedder.encode([f"{n}: {CATEGORIES[n]}" for n in labels])
        label, score = classify(
            embedder.encode([args.text])[0], label_vecs, labels, args.threshold
        )
        print(f"{label}  (similarity {score:.2f})")
        return

    doc_vecs = embedder.encode([f"{f['question']} {f['answer']}" for f in faqs])

    if args.command == "search":
        hits = top_k(embedder.encode([args.query])[0], doc_vecs, max(args.k, 1))
        for i, score in hits:
            print(f"{score:.2f}  {faqs[i]['question']}\n      {faqs[i]['answer']}")
    elif args.command == "related":
        if not 1 <= args.number <= len(faqs):
            raise SystemExit(f"Number must be between 1 and {len(faqs)}.")
        for i, score in recommend(args.number - 1, doc_vecs):
            print(f"{score:.2f}  {faqs[i]['question']}")
    else:  # outliers
        nearest = [
            (recommend(i, doc_vecs, 1), f["question"]) for i, f in enumerate(faqs)
        ]
        ranked = sorted((hits[0][1], q) for hits, q in nearest if hits)
        for score, question in ranked[:3]:
            print(f"closest neighbour {score:.2f}  {question}")


if __name__ == "__main__":
    main()
