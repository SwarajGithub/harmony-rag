from utils import call_llm

class ContextualQuestion:

    def get_contextual_questions(self, user_entities, document_entities, user_question, conflicting_reason):
        system_prompt = (
            "Write one search question that would retrieve the documents missing from this set. "
            "Use the original question, the entities, and the conflict reason. "
            "Return only that question."
        )
        user_prompt = (
            f"User Question: {user_question}\n"
            f"User Entities: {user_entities}\n"
            f"Document Entities: {document_entities}\n"
            f"Conflict reason: {conflicting_reason}"
        )
        question = (call_llm(system_prompt, user_prompt, max_tokens=512) or "").strip()
        return question or str(user_question or "").strip()