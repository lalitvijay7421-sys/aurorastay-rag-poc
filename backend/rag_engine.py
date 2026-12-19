"""Retrieval Augmented Generation engine for the AuroraStay policy assistant.

Packages the pipeline validated in the project notebook:
  retrieve (ChromaDB + BGE embeddings) -> generate (grounded, JSON-constrained) -> escalate-or-answer.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# --------------------------------------------------------------------------- configuration
VECTORSTORE_DIR = os.environ.get("VECTORSTORE_DIR", os.path.join(os.path.dirname(__file__), "vectorstore"))
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "aurorastay_policies")
EMBED_MODEL     = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
GEN_MODEL       = os.environ.get("GEN_MODEL", "gpt-4o-mini")
DEFAULT_TOP_K   = int(os.environ.get("TOP_K", "6"))
MIN_SIMILARITY  = float(os.environ.get("MIN_SIMILARITY", "0.45"))
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

SYSTEM_PROMPT = (
    "You are AuroraStay Hotels' internal policy assistant. You support front-desk and guest-service "
    "staff by answering questions strictly from AuroraStay's own policy documents.\n\n"
    "Rules you must follow:\n"
    "1. Use ONLY the numbered SOURCES provided. Never use outside knowledge about hotels, and never "
    "invent a figure, time, deadline or fee that is not written in a source.\n"
    "2. Property-specific values (check-in time, parking, pet fee, breakfast price) must be taken "
    "from the row for the property the user named. NEVER transfer a value from one property to "
    "another. If the named property is not in the sources, say so.\n"
    "3. Preserve the policy's own caution. If a source says something is subject to availability, not "
    "guaranteed, property-specific, or must be verified against the live profile or the reservation "
    "confirmation, keep that qualification in your answer. Do not turn a conditional rule into a "
    "promise.\n"
    "4. Cite the sources you used inline as [S1], [S2], ... after the sentence they support.\n"
    "5. Be concise and operational - 2 to 5 sentences, in the register a colleague would use. "
    "No preamble.\n"
    "6. If the sources do not contain the answer, do not guess. State what is missing and that the "
    "query should go to the property team.\n\n"
    'Return a JSON object with exactly these keys:\n'
    '  "answer"      : string - the answer for the staff member, with inline [Sn] citations.\n'
    '  "coverage"    : "full" | "partial" | "none" - how completely the sources answer the question.\n'
    '  "sources_used": array of integers - the source numbers you actually relied on.\n'
)

USER_TEMPLATE = "SOURCES\n{sources}\n\nQUESTION\n{question}\n"


class RagEngine:
    """Loads the encoder and the persisted Chroma index once, then serves queries."""

    def __init__(self) -> None:
        manifest_path = os.path.join(os.path.dirname(__file__), "vectorstore_manifest.json")
        self.manifest: Dict[str, Any] = {}
        if os.path.exists(manifest_path):
            with open(manifest_path) as fh:
                self.manifest = json.load(fh)
            indexed_with = self.manifest.get("embedding_model")
            if indexed_with and indexed_with != EMBED_MODEL:
                # Querying an index with a different encoder returns plausible-looking nonsense
                # rather than an error, so fail loudly at start-up instead.
                raise RuntimeError(
                    f"Vector store was built with '{indexed_with}' but EMBED_MODEL is "
                    f"'{EMBED_MODEL}'. Refusing to serve a mismatched index."
                )

        self.encoder = SentenceTransformer(EMBED_MODEL, device="cpu")
        self.client = chromadb.PersistentClient(
            path=VECTORSTORE_DIR, settings=Settings(anonymized_telemetry=False))
        self.collection = self.client.get_collection(COLLECTION_NAME)
        self.llm = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=OPENAI_BASE_URL)

    # ----------------------------------------------------------------- retrieval
    def embed_query(self, question: str) -> List[float]:
        return self.encoder.encode([BGE_QUERY_INSTRUCTION + question],
                                   normalize_embeddings=True,
                                   show_progress_bar=False).tolist()[0]

    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K,
                 policy_codes: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        where = {"policy_code": {"$in": policy_codes}} if policy_codes else None
        res = self.collection.query(query_embeddings=[self.embed_query(question)],
                                    n_results=top_k, where=where,
                                    include=["documents", "metadatas", "distances"])
        hits = []
        for rank, (doc, meta, dist) in enumerate(
                zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1):
            hits.append({
                "rank": rank,
                "similarity": round(1.0 - float(dist), 4),
                "citation": (f"{meta['doc_title']} | Section {meta['section_no']}, "
                             f"{meta['section_name']} (p.{meta['page']})"),
                "text": doc,
                "policy_code": meta["policy_code"],
                "page": meta["page"],
                "kind": meta["kind"],
            })
        return hits

    # ---------------------------------------------------------------- generation
    def generate(self, question: str, hits: List[Dict[str, Any]]) -> Dict[str, Any]:
        sources = "\n\n".join(f"[S{h['rank']}] {h['citation']}\n{h['text']}" for h in hits)
        resp = self.llm.chat.completions.create(
            model=GEN_MODEL, temperature=0.0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": USER_TEMPLATE.format(
                          sources=sources, question=question)}])
        raw = resp.choices[0].message.content
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"answer": raw, "coverage": "partial", "sources_used": []}
        return {
            "answer": str(parsed.get("answer", "")).strip(),
            "coverage": str(parsed.get("coverage", "partial")).lower(),
            "sources_used": [int(s) for s in parsed.get("sources_used", []) if str(s).isdigit()],
            "usage": {"prompt_tokens": resp.usage.prompt_tokens,
                      "completion_tokens": resp.usage.completion_tokens},
        }

    # ------------------------------------------------------------------ pipeline
    def answer(self, question: str, top_k: int = DEFAULT_TOP_K,
               policy_codes: Optional[List[str]] = None) -> Dict[str, Any]:
        t0 = time.time()
        hits = self.retrieve(question, top_k=top_k, policy_codes=policy_codes)
        retrieval_ms = (time.time() - t0) * 1000
        if not hits:
            return {"question": question, "answer": "No policy content is indexed for this query.",
                    "coverage": "none", "escalate": True, "escalation_reason": "empty index",
                    "sources": [], "latency_ms": round(retrieval_ms)}

        t1 = time.time()
        gen = self.generate(question, hits)
        generation_ms = (time.time() - t1) * 1000

        best_sim = hits[0]["similarity"]
        if gen["coverage"] == "none":
            escalate, reason = True, "model reported the policies do not cover the question"
        elif best_sim < MIN_SIMILARITY:
            escalate, reason = True, f"weak retrieval (best similarity {best_sim:.2f} < {MIN_SIMILARITY})"
        else:
            escalate, reason = False, ""

        used = set(gen["sources_used"]) or {h["rank"] for h in hits}
        return {
            "question": question,
            "answer": gen["answer"],
            "coverage": gen["coverage"],
            "escalate": escalate,
            "escalation_reason": reason,
            "best_similarity": best_sim,
            "sources": [dict(h, used=h["rank"] in used) for h in hits],
            "latency_ms": round(retrieval_ms + generation_ms),
            "timings_ms": {"retrieval": round(retrieval_ms), "generation": round(generation_ms)},
            "usage": gen["usage"],
        }
