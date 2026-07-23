"""
retriever.py — reusable search() function for Step 3 (and later, Step 6).

Loads a FAISS index built by build_faiss_index.py and lets you search it
with a claim (or any text) to get the top-k most similar evidence entries.
"""

import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


def resolve_path(path):
    path = Path(path).expanduser()
    if path.is_absolute():
        return path

    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / path,
        Path.cwd() / path,
        Path(__file__).resolve().parent / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


class EvidenceRetriever:
    def __init__(self, index_prefix, model_name="sentence-transformers/LaBSE"):
        index_prefix = resolve_path(index_prefix)
        self.index = faiss.read_index(str(index_prefix) + ".faiss")
        with open(str(index_prefix) + "_ids.json", "r", encoding="utf-8") as f:
            self.ids = json.load(f)
        with open(str(index_prefix) + "_texts.json", "r", encoding="utf-8") as f:
            self.texts = json.load(f)
        self.model = SentenceTransformer(model_name)

    def search(self, query_text, k=3):
        """Returns a list of (evidence_id, evidence_text, score) tuples, best match first."""
        query_embedding = self.model.encode(
            [query_text], normalize_embeddings=True, convert_to_numpy=True
        )
        scores, positions = self.index.search(query_embedding, k)
        results = []
        for pos, score in zip(positions[0], scores[0]):
            if pos == -1:
                continue  # FAISS pads with -1 if fewer than k results exist
            results.append((self.ids[pos], self.texts[pos], float(score)))
        return results

    def search_batch(self, query_texts, k=3, batch_size=64):
        """Same as search(), but for many queries at once — much faster than looping search()."""
        query_embeddings = self.model.encode(
            query_texts, batch_size=batch_size, show_progress_bar=True,
            normalize_embeddings=True, convert_to_numpy=True,
        )
        scores, positions = self.index.search(query_embeddings, k)
        all_results = []
        for row_positions, row_scores in zip(positions, scores):
            results = []
            for pos, score in zip(row_positions, row_scores):
                if pos == -1:
                    continue
                results.append((self.ids[pos], self.texts[pos], float(score)))
            all_results.append(results)
        return all_results
