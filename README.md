# FAQ Semantic Search + Zero-Shot Classifier

## Setup (VS Code terminal)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

The first run downloads the embedding model (under 100 MB). After that it runs locally and free.

## Try it
    python main.py search "I can't log in"
    python main.py classify "money was taken from my bank two times"
    python main.py related 4
    python main.py outliers
    pytest

## How it works
1. `embedder.py` turns each text into a vector; similar meanings give nearby vectors.
2. Search: embed the query, rank FAQs by cosine similarity.
3. Classify: embed category descriptions, pick the closest one.
4. Recommend: the nearest neighbours of an item.
5. Anomaly detection: items whose nearest neighbour is still far away.

## Experiments
- Change the category descriptions to single words and compare results.
- Tune `--threshold` using both relevant and off-topic text (e.g. "best pizza recipe").
- Use your own file: `python main.py --data products.json search "..."`
  (each item needs `question` and `answer`; for products, use name and description).
