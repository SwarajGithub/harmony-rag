
from typing import TypedDict, List
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    top_k: int

    messages: List[BaseMessage]
    user_question: str
    documents_fetched: list
    further_questions: str
    final_documents_fetched: list
    re_ranker: list

    tools_called: list

    user_question_entities: list
    document_entities: list
    relationships: dict
    context: dict

    is_conflicting: bool
    conflicting_reason: str

    interactive: bool
    interactive_question: str
    user_answer: str

    retry_count: int
    max_retries: int = 3
