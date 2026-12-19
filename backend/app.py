"""Flask API for the AuroraStay Hotels policy assistant (POC)."""
from __future__ import annotations

import logging
import os
import traceback

from flask import Flask, jsonify, request

from rag_engine import (RagEngine, COLLECTION_NAME, EMBED_MODEL, GEN_MODEL,
                        DEFAULT_TOP_K, MIN_SIMILARITY)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("aurorastay-api")

app = Flask(__name__)

log.info("loading RAG engine ...")
engine = RagEngine()          # encoder + Chroma index load once, at import
log.info("engine ready: %s chunks", engine.collection.count())

MAX_TOP_K = 12


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "collection": COLLECTION_NAME,
        "chunks": engine.collection.count(),
        "embedding_model": EMBED_MODEL,
        "generation_model": GEN_MODEL,
        "default_top_k": DEFAULT_TOP_K,
        "min_similarity": MIN_SIMILARITY,
    })


@app.get("/meta")
def meta():
    return jsonify(engine.manifest)


@app.post("/query")
def query():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()
    if not question:
        return jsonify({"error": "field 'question' is required"}), 400

    try:
        top_k = int(payload.get("top_k", DEFAULT_TOP_K))
    except (TypeError, ValueError):
        return jsonify({"error": "'top_k' must be an integer"}), 400
    top_k = max(1, min(top_k, MAX_TOP_K))

    codes = payload.get("policy_codes") or None
    if codes is not None and not isinstance(codes, list):
        return jsonify({"error": "'policy_codes' must be a list"}), 400

    try:
        result = engine.answer(question, top_k=top_k, policy_codes=codes)
    except Exception as exc:
        log.error("query failed: %s\n%s", exc, traceback.format_exc())
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

    log.info("q=%r coverage=%s escalate=%s %sms",
             question[:70], result["coverage"], result["escalate"], result["latency_ms"])
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), threaded=True)
