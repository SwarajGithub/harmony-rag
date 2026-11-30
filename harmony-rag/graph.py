from langgraph.graph import StateGraph, END

from agent_state import AgentState
from nodes.rag import RAG
from nodes.extract_entities import NLI
from nodes.context import Context
from nodes.ranker import Reranker
from evals.find_conflicts import ConflictEvaluator
from nodes.find_missing_fact import ContextualQuestion

from utils import Logger, call_llm

log_prefix = "agent.graph"
logger = Logger()


def _residence_place(tools) -> str:
    if not isinstance(tools, list):
        return ""
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("name") != "get_current_user_profile":
            continue
        response = tool.get("tool_response") or {}
        if isinstance(response, dict) and response.get("location"):
            return str(response["location"])
    return ""


def _doc_list(value) -> list:
    if isinstance(value, dict):
        for child in value.values():
            if isinstance(child, list):
                found = _doc_list(child)
                if found:
                    return found
        return [value]
    if isinstance(value, list):
        return [item if isinstance(item, dict) else {"document_text": str(item)} for item in value]
    return []


def _merge_documents(previous, fetched):
    merged = []
    seen = set()
    for doc in list(previous or []) + list(fetched or []):
        doc_id = doc.get("doc_id") if isinstance(doc, dict) else None
        key = ("id", doc_id) if doc_id is not None else ("raw", repr(doc))
        if key in seen:
            continue
        seen.add(key)
        merged.append(doc)
    return merged


class Graph:
    def __init__(self):
        self.workflow = StateGraph(AgentState)
        self._pending_questions = {}
        self.define_graph()

    def compile(self):
        from langgraph.checkpoint.memory import InMemorySaver
        return self.workflow.compile(checkpointer=InMemorySaver())

    def _log_step(self, step, state, detail=""):
        retry = state.get("retry_count", 0)
        message = f"iteration={retry} step={step}"
        if detail:
            message = f"{message} {detail}"
        logger.log_info(log_prefix, message)

    def _logged(self, step, fn):
        def wrapped(state):
            self._log_step(step, state)
            return fn(state)
        return wrapped

    def _logged_route(self, step, fn):
        def wrapped(state):
            decision = fn(state)
            self._log_step(step, state, f"-> {decision}")
            return decision
        return wrapped

    def rag(self, state: AgentState) -> dict:
        rag  =RAG()
        result = rag.fetch_documents(state['user_question'], state['top_k'])
        return {'documents_fetched': result}


    def extract_entities_from_user_question(self, state: AgentState) -> dict:
        nli = NLI()
        result = nli.extract_entities(state['user_question'])
        return {'user_question_entities': result}


    def extract_entities_from_documents(self, state: AgentState) -> dict:
        nli = NLI()
        result = [nli.extract_entities(document) for document in state['documents_fetched']]
        return {'document_entities': result}

    def get_context(self, state: AgentState) -> dict:
        context = Context()
        response = context.get_context(state['user_question_entities'], state['document_entities'], state['user_question'])
        return {"tools_called": response}

    def rank_document(self, state: AgentState) -> dict:
        ranker = Reranker()
        place = _residence_place(state.get("tools_called"))
        response = ranker.rank_document(
            state['user_question'], state['documents_fetched'], state['user_question_entities'], place,
        )
        ranked = _doc_list(response) or _doc_list(state.get("documents_fetched"))
        print(f"[harmony-rag] ranked {len(ranked)} document(s); residence={place or 'unknown'}", flush=True)
        return {"re_ranker": ranked}

    def conflict_evaluator(self, state: AgentState) -> dict:
        evaluator = ConflictEvaluator()
        place = _residence_place(state.get("tools_called"))
        response = evaluator.evaluate(state['re_ranker'], state['user_question'], state['user_question_entities'],
                                      state['top_k'], place)
        return {
            "is_conflicting": response.get('result'),
            "conflicting_reason": response.get('reason')
        }

    def conflict_evaluator_decision(self, state: AgentState) -> bool:
        value = state['is_conflicting']
        if isinstance(value, str):
            return value.strip().lower() == "true"
        return bool(value)

    def share_documents(self, state: AgentState) -> dict:
        logger.log_debug(log_prefix, state)
        ranked = _doc_list(state.get("re_ranker")) or _doc_list(state.get("documents_fetched"))
        limit = int(state.get("top_k") or 3)
        chosen = ranked[:limit]
        print(f"[harmony-rag] sharing {len(chosen)} of {len(ranked)} document(s)", flush=True)
        return {'final_documents_fetched': chosen}

    def increment_curr_iter(self, state: AgentState) -> dict:
        return {"retry_count": state.get("retry_count", 0) + 1}

    def max_iter_evaluator(self, state: AgentState) -> bool:
        logger.log_debug(log_prefix, state)
        curr_iter = state['retry_count']
        max_iter = state['max_retries']
        return curr_iter > max_iter

    def enrich_and_fetch_more_documents(self, state: AgentState) -> dict:
        logger.log_debug(log_prefix, state)
        question = ContextualQuestion()
        response = question.get_contextual_questions(state['user_question_entities'], state['document_entities'], state['user_question'], state['conflicting_reason'])
        return {"further_questions": response}

    def _question_for_user(self, state: AgentState) -> str:
        system_prompt = (
            "The document search has finished. Ask the user one short question that would "
            "help the next search find a better set of documents. Return only the question."
        )
        user_prompt = (
            f"User question: {state.get('user_question')}\n"
            f"Conflict reason: {state.get('conflicting_reason')}\n"
            f"Documents: {state.get('final_documents_fetched')}"
        )
        question = call_llm(system_prompt, user_prompt, max_tokens=256)
        return (question or "").strip() or "What should the next search focus on?"

    def _answer_to_query(self, state: AgentState, question: str, answer: str) -> str:
        system_prompt = (
            "Turn the user's answer into one search query for a RAG database. "
            "Keep the original question and add the clarification. Return only the query."
        )
        user_prompt = (
            f"Original question: {state.get('user_question')}\n"
            f"Question asked: {question}\n"
            f"User answer: {answer}\n"
            f"Conflict reason: {state.get('conflicting_reason')}"
        )
        query = call_llm(system_prompt, user_prompt, max_tokens=512)
        return (query or "").strip() or f"{state.get('user_question')}\n{answer}"

    def should_ask_user(self, state: AgentState) -> bool:
        return bool(state["interactive"])

    def ask_user(self, state: AgentState) -> dict:
        from langgraph.config import get_config
        from langgraph.types import interrupt

        thread_id = "default"
        try:
            thread_id = get_config().get("configurable", {}).get("thread_id") or thread_id
        except Exception:
            pass
        question = self._pending_questions.get(thread_id)
        if not question:
            question = self._question_for_user(state)
            self._pending_questions[thread_id] = question
        answer = interrupt(question)
        self._pending_questions.pop(thread_id, None)
        answer = answer.strip() if isinstance(answer, str) else str(answer or "").strip()
        return {
            "interactive_question": question,
            "user_answer": answer,
            "further_questions": self._answer_to_query(state, question, answer),
            "user_question": f"{state.get('user_question')}\nClarification: {answer}",
            "retry_count": 0,
        }

    def fetch_more_documents(self, state: AgentState) -> dict:
        logger.log_debug(log_prefix, state)
        question = f"{state['user_question']}\n{state['further_questions']}"
        rag = RAG()
        result = rag.fetch_documents(question=question, top_k=state['top_k'])
        return {'documents_fetched': _merge_documents(state.get('documents_fetched'), result)}


    def define_graph(self):

        self.workflow.add_node("rag", self._logged("rag", self.rag))
        self.workflow.add_node("extract_entities_from_user_question", self._logged("extract_entities_from_user_question", self.extract_entities_from_user_question))
        self.workflow.add_node("extract_entities_from_documents", self._logged("extract_entities_from_documents", self.extract_entities_from_documents))
        self.workflow.add_node("get_context", self._logged("get_context", self.get_context))
        self.workflow.add_node("rank_document", self._logged("rank_document", self.rank_document))
        self.workflow.add_node("conflict_evaluator", self._logged("conflict_evaluator", self.conflict_evaluator))
        self.workflow.add_node("share_documents", self._logged("share_documents", self.share_documents))
        self.workflow.add_node("increment_iteration", self._logged("increment_iteration", self.increment_curr_iter))
        self.workflow.add_node("enrich_and_fetch_more_documents", self._logged("enrich_and_fetch_more_documents", self.enrich_and_fetch_more_documents))
        self.workflow.add_node("fetch_more_documents", self._logged("fetch_more_documents", self.fetch_more_documents))
        self.workflow.add_node("ask_user", self._logged("ask_user", self.ask_user))


        self.workflow.set_entry_point("rag")
        self.workflow.add_edge("rag", "extract_entities_from_user_question")
        self.workflow.add_edge("rag", "extract_entities_from_documents")
        self.workflow.add_edge("extract_entities_from_user_question", "get_context")
        self.workflow.add_edge("extract_entities_from_documents", "get_context")
        self.workflow.add_edge("get_context", "rank_document")
        self.workflow.add_edge("rank_document", "conflict_evaluator")
        self.workflow.add_conditional_edges("conflict_evaluator", self._logged_route("conflict_evaluator", self.conflict_evaluator_decision), {
            False: "share_documents",
            True: "increment_iteration"
        })
        self.workflow.add_conditional_edges("share_documents", self._logged_route("interactive", self.should_ask_user), {
            True: "ask_user",
            False: END,
        })
        self.workflow.add_edge("ask_user", "fetch_more_documents")

        self.workflow.add_conditional_edges("increment_iteration", self._logged_route("max_iter_evaluator", self.max_iter_evaluator), {
            True: "share_documents",
            False: "enrich_and_fetch_more_documents"
        })
        self.workflow.add_edge("enrich_and_fetch_more_documents", "fetch_more_documents")
        self.workflow.add_edge("fetch_more_documents", "extract_entities_from_documents")








