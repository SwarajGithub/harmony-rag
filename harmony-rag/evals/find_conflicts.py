from utils import call_llm, loads_model_json

class ConflictEvaluator:
    def evaluate(self, re_ranker, user_question, user_entities, top_k, user_place=""):
        system_message = """You are a Decision Maker. You will be given a re_ranker output, a user question and few user entities.
Find whether the ranked documents conflict with the question or with each other on geography, concept, or technical requirements.
If the question is about a state, jurisdiction, or other place, documents that name different places conflict. Colorado and California conflict for a question about a state or a neighbouring state.
If a residence place is given, a document about a different place conflicts with that residence reading.
Return true when such a conflict is present. Return false only when the documents agree on the place, concept, and technical point the question needs, or that axis does not apply.
Return only valid JSON: {"result": false, "reason": "<why>"}"""

        user_message = (
            f"ReRanker output: {re_ranker[:top_k]}\n"
            f"User question: {user_question}\n"
            f"Residence place: {user_place or 'unknown'}\n"
            f"User entities: {user_entities}"
        )
        try:
            payload = loads_model_json(call_llm(system_message, user_message, 8192))
        except (ValueError, SyntaxError):
            return {"result": False, "reason": "The conflict evaluator returned no decision, so the current documents are kept."}
        if isinstance(payload, list):
            payload = payload[0] if payload and isinstance(payload[0], dict) else {}
        if not isinstance(payload, dict):
            return {"result": False, "reason": str(payload)}
        return payload