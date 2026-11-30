from utils import call_llm_with_tools
from tools.context import ContextTool

class Context:

    def get_context(self, user_entities, document_entities, user_question):
        tools = ContextTool.get_all()

        system_prompt = (
            "You are a context-routing assistant. Inspect the user question, user entities, and document entities.\n"
            "Trigger the appropriate tool(s) whenever runtime context is needed:\n"
            "- Call `get_current_user_profile` if the question or entities reference the user's location, home state, "
            "relative geography (such as 'neighbouring state' or 'local'), or organization type.\n"
            "- Call `get_current_location` if network/server geolocation is needed.\n"
            "- Call `get_current_time` if temporal context (current date, year, or regulation validity period) is needed.\n"
            "If none of the tools are needed, do not call any tools."
        )

        user_prompt = (
            f"User Question: {user_question}\n"
            f"User Entities: {user_entities}\n"
            f"Document Entities: {document_entities}"
        )

        called = call_llm_with_tools(system_prompt, user_prompt, tools, max_tokens=6192)
        return _require_geography_profile(user_question, user_entities, document_entities, called)


def _needs_residence(user_question, user_entities, document_entities) -> bool:
    text = f"{user_question}\n{user_entities}\n{document_entities}".lower()
    markers = (
        "state", "neighbour", "neighbor", "local", "jurisdiction", "region",
        "geograph", "reside", "where i", "current state", "my state",
    )
    if any(marker in text for marker in markers):
        return True
    return _has_geographical_reading(user_entities) or _has_geographical_reading(document_entities)


def _has_geographical_reading(value) -> bool:
    if isinstance(value, dict):
        axis = str(value.get("axis") or "").lower()
        if axis == "geographical":
            return True
        return any(_has_geographical_reading(child) for child in value.values())
    if isinstance(value, list):
        return any(_has_geographical_reading(child) for child in value)
    return False


def _require_geography_profile(user_question, user_entities, document_entities, called):
    if not isinstance(called, list):
        called = []
    names = {item.get("name") for item in called if isinstance(item, dict)}
    if "get_current_user_profile" in names or not _needs_residence(user_question, user_entities, document_entities):
        return called
    profile = ContextTool.get_current_user_profile.invoke({})
    return [*called, {"name": "get_current_user_profile", "tool_response": profile}]