from utils import call_llm, loads_model_json

class Reranker:

    def rank_document(self, user_question, fetched_documents, question_entities, user_place="") -> list:
        system_message = """You are a RAG re-ranker. Rank each fetched document against the user question and the entities extracted from that question.
Those entities include every reading the extractor found. A phrase can mean more than one thing. "Current state" can mean the state the person resides in, and it can also mean the present way or condition. Other phrases can likewise be a place or a status, a person or a role, a time or a procedure. Do not collapse them to one meaning.
Judge contradiction on three axes, using the reading that applies:
- geographical: a residence, place, jurisdiction, or region reading
- conceptual: a present way, condition, claim, or idea reading
- technical: procedures, requirements, mechanisms, or specifications
A document about a different place contradicts the residence reading. It does not automatically agree with the present-condition reading. A document about the present condition does not automatically agree with the residence reading.
If the question depends on one place and the documents name different places, such as Colorado and California, those documents contradict each other on the geographical axis.
The residence place is supplied separately. Use it only for a geographical or residence reading. Do not use time, organization, or other tool results.
If a residence place is known, a document about a different place contradicts that reading. Compare the documents with the question, its extracted readings, the residence place, and each other.
A document that fits none of the readings, or contradicts a reading the question needs, scores lower. Highest confidence first.
Return only this JSON list:
[{
    "document_name": "<doc name>",
    "document_text": "<text>",
    "reading_used": "<which extracted sense this document was scored against>",
    "geographical": "agree | contradict | not_applicable",
    "conceptual": "agree | contradict | not_applicable",
    "technical": "agree | contradict | not_applicable",
    "confidence_score": "70%",
    "score_reason": "<which reading and which axes set the score>"
}]
"""
        user_message = (
            f"User Question: {user_question}\n"
            f"Residence place for a geographical reading: {user_place or 'unknown'}\n"
            f"Question entities and readings: {question_entities}\n"
            f"Fetched Documents: {fetched_documents}"
        )
        raw = call_llm(system_message, user_message, max_tokens=6192)
        try:
            docs = loads_model_json(raw)
        except (ValueError, SyntaxError):
            print("[harmony-rag] reranker returned no JSON; keeping fetched order", flush=True)
            return _keep_fetched_order(fetched_documents)


        if isinstance(docs, dict):
            nested = next((val for val in docs.values() if isinstance(val, list)), None)
            docs = nested if nested is not None else [docs]
        if not isinstance(docs, list):
            docs = []
        docs = [doc for doc in docs if isinstance(doc, dict)]
        if not docs:
            print("[harmony-rag] reranker returned no documents; keeping fetched order", flush=True)
            return _keep_fetched_order(fetched_documents)
        sorted_docs = sorted(docs, key=_confidence, reverse=True)
        return sorted_docs


def _confidence(doc) -> float:
    try:
        return float(str(doc.get("confidence_score", "0")).rstrip("%").strip())
    except (TypeError, ValueError):
        return 0.0


def _keep_fetched_order(fetched_documents) -> list:
    ranked = []
    documents = list(fetched_documents or [])
    total = max(len(documents), 1)
    for index, doc in enumerate(documents):
        if not isinstance(doc, dict):
            doc = {"document_text": str(doc)}
        ranked.append({
            **doc,
            "document_name": doc.get("document_name") or doc.get("doc_id") or doc.get("citation") or "document",
            "document_text": doc.get("document_text") or doc.get("raw_text") or "",
            "confidence_score": f"{max(1, 100 - index * (100 // total))}%",
            "score_reason": "The reranker returned no ranking, so the fetched order was kept.",
        })
    return ranked
