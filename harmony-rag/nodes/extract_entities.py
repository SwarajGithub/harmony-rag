import spacy
from utils import Logger, call_llm, loads_model_json

class NLI:
    def __init__(self):
        self.system_message = """You are an expert entity resolver. Read the text and list every entity, including phrases that can mean more than one thing.
Do not collapse an ambiguous phrase to a single meaning. Give each plausible reading.
"Current state" is one example, not the only one. It can mean the state the person resides in, and it can also mean the present way or condition of what is being asked. Keep both.
Do the same for other phrases that can be read in more than one way, such as a place versus a status, a person versus a role, or a time versus a procedure.
Return only a JSON list:
[{
    "entity_name": "<phrase as written>",
    "entity_type": "<geographical, temporal, factual, conceptual, technical, or ambiguous>",
    "readings": [
        {"sense": "<one meaning>", "axis": "<geographical | conceptual | technical | temporal>"},
        {"sense": "<another meaning, when the phrase allows it>", "axis": "<geographical | conceptual | technical | temporal>"}
    ],
    "description": "<why this phrase was extracted>"
}]
"""


    def extract_entities(self, doc: str) -> list:
        user_message = f"""Text: {doc}"""
        raw = call_llm(self.system_message, user_message, max_tokens=2048)
        log = Logger()
        log.log_debug("extract_entities", f"{raw}")
        try:
            parsed = loads_model_json(raw)
        except (ValueError, SyntaxError):
            return [{"entity_name": str(raw)[:200], "entity_type": "unparsed", "readings": [], "description": str(raw)}]
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            return []
        return [item for item in parsed if isinstance(item, dict)]