"""
build_faiss_index.py — Step 3 of the IndicClaimVer@FIRE-2026 project.

Embeds an evidence pool with a sentence embedding model and builds a
FAISS index for fast nearest-neighbor search. Run this once per pool
(train/dev pool and test pool are separate — build both).

Usage:
    python build_faiss_index.py \
        --evidence_pool "IndicClaimVer@FIRE/SubTask 1/evidence_pool.json" \
        --output_prefix indices/devtrain \
        --model sentence-transformers/LaBSE

    python build_faiss_index.py \
        --evidence_pool "IndicClaimVer@FIRE/Test SubTask 1/evidence_pool_test.json" \
        --output_prefix indices/test \
        --model sentence-transformers/LaBSE

Outputs (given --output_prefix indices/devtrain):
    indices/devtrain.faiss       — the FAISS index itself
    indices/devtrain_ids.json    — ordered list of evidence IDs, position i matches index row i
    indices/devtrain_texts.json  — ordered list of evidence texts, same position mapping
"""

import argparse
import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

from data_loader import load_evidence_pool, resolve_path


def build_index(evidence_pool_path, output_prefix, model_name, batch_size=64):
    evidence_pool_path = resolve_path(evidence_pool_path)
    output_prefix = resolve_path(output_prefix)

    print(f"Loading evidence pool from {evidence_pool_path} ...")
    pool = load_evidence_pool(evidence_pool_path)  # {id: text}
    ids = list(pool.keys())
    texts = list(pool.values())
    print(f"  {len(texts)} evidence entries.")

    print(f"Loading embedding model {model_name} ...")
    model = SentenceTransformer(model_name)

    print("Encoding evidence texts (this is the slow step, only done once per pool) ...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,  # so inner product == cosine similarity
        convert_to_numpy=True,
    )

    print("Building FAISS index ...")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(output_prefix) + ".faiss")
    with open(str(output_prefix) + "_ids.json", "w", encoding="utf-8") as f:
        json.dump(ids, f, ensure_ascii=False)
    with open(str(output_prefix) + "_texts.json", "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)

    print(f"Saved index to {output_prefix}.faiss (+ _ids.json, _texts.json)")
    return index, ids, texts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence_pool", required=True, help="Path to evidence_pool.json or evidence_pool_test.json")
    parser.add_argument("--output_prefix", required=True, help="Output path prefix, e.g. indices/devtrain")
    parser.add_argument("--model", default="sentence-transformers/LaBSE", help="Embedding model name or local path")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    build_index(args.evidence_pool, args.output_prefix, args.model, args.batch_size)
