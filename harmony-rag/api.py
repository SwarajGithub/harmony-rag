import json
import queue
import re
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HOST = "127.0.0.1"
PORT = 8787
MAX_QUESTION = 4000

NODES = {
    "rag": ("retrieval", "fetched", "Documents fetched for the question."),
    "extract_entities_from_user_question": ("entities", "extracted", "Entities taken from the question."),
    "extract_entities_from_documents": ("entities", "extracted", "Entities taken from each fetched document."),
    "get_context": ("tool", "called", "Tools selected from the question and document entities."),
    "rank_document": ("score", "ranked", "Documents ranked against the question and each extracted reading on geographical, conceptual, and technical contradiction."),
    "conflict_evaluator": ("decision", "evaluated", "Conflict evaluator checked the ranked documents."),
    "share_documents": ("outcome", "returned", "Final documents selected for this run."),
    "increment_iteration": ("loop", "retry", "Started another pass."),
    "enrich_and_fetch_more_documents": ("decision", "asked", "Built a follow-up question from the conflict."),
    "fetch_more_documents": ("retrieval", "fetched", "Fetched more documents and kept the earlier set."),
    "ask_user": ("decision", "continued", "Used your answer to build the next search."),
}


def coerce_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def confidence_number(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.rstrip("%").strip())
        except ValueError:
            return None
    return None


def as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def public_doc(row) -> dict:
    if not isinstance(row, dict):
        text = str(row)
        return {"doc_id": text[:80] or "document", "excerpt": text[:700]}
    text = as_text(row.get("raw_text") or row.get("document_text") or "")
    name = row.get("doc_id") or row.get("document_name") or row.get("citation") or "document"
    confidence = confidence_number(row.get("confidence_score"))
    reason = as_text(row.get("score_reason") or "")
    doc = {
        "doc_id": str(name),
        "citation": row.get("citation") or row.get("document_name") or "",
        "excerpt": str(text)[:700],
        "retrieval_score": row.get("rrf_score"),
        "fetch_route": {
            "method": "vector" if row.get("doc_id") else "rerank",
            "reason": reason or as_text(row.get("inferred_topic")),
        },
    }
    if confidence is not None:
        doc["rerank_score"] = confidence
        doc["decision"] = {"confidence": confidence, "why": reason, "kept": True}
    elif reason:
        doc["decision"] = {"why": reason, "kept": True}
    return doc


def entity_labels(value) -> list:
    labels = []

    def walk(item):
        if len(labels) >= 24:
            return
        if isinstance(item, dict):
            name = item.get("entity_name") or item.get("name")
            if name:
                labels.append(str(name))
            for reading in item.get("readings") or []:
                if len(labels) >= 24:
                    return
                sense = reading.get("sense") if isinstance(reading, dict) else reading
                if sense:
                    labels.append(str(sense)[:80])
            if not name and not item.get("readings"):
                for child in item.values():
                    walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)
        elif isinstance(item, str) and item.strip():
            labels.append(item.strip()[:80])

    walk(value)
    return labels


def tool_labels(tools) -> list:
    if not isinstance(tools, list):
        return []
    names = []
    for tool in tools:
        if isinstance(tool, dict) and tool.get("name"):
            names.append(str(tool["name"]))
        elif isinstance(tool, str) and tool.strip():
            names.append(tool.strip())
    return names


def project_update(name, update, state, seq) -> dict:
    kind, action, why = NODES.get(name, ("decision", "ran", name))
    update = update if isinstance(update, dict) else {"output": update}
    documents = []
    detail = {
        "iteration": state.get("retry_count") or 0,
        "max_retries": 3 if state.get("max_retries") is None else state.get("max_retries"),
    }
    if name in ("rag", "fetch_more_documents"):
        documents = [public_doc(doc) for doc in update.get("documents_fetched") or []]
        detail["count"] = len(documents)
        why = f"{why} {len(documents)} in the working set."
    elif name == "extract_entities_from_user_question":
        detail["entities"] = entity_labels(update.get("user_question_entities"))
        detail["output"] = update.get("user_question_entities")
    elif name == "extract_entities_from_documents":
        detail["entities"] = entity_labels(update.get("document_entities"))
        detail["output"] = update.get("document_entities")
    elif name == "get_context":
        tools = update.get("tools_called") or []
        detail["tools"] = tool_labels(tools)
        detail["output"] = tools
        place = ""
        for tool in tools if isinstance(tools, list) else []:
            if isinstance(tool, dict) and tool.get("name") == "get_current_user_profile":
                response = tool.get("tool_response") or {}
                if isinstance(response, dict):
                    place = str(response.get("location") or "")
        if place:
            why = f"Geography: the residence reading uses {place}."
        elif detail["tools"]:
            why = f"Called {len(detail['tools'])} tool(s)."
        else:
            why = "No tools were needed."
    elif name == "rank_document":
        ranked = update.get("re_ranker") or []
        documents = [public_doc(doc) for doc in ranked]
        detail["output"] = ranked
    elif name == "conflict_evaluator":
        detail["has_contradiction"] = coerce_bool(update.get("is_conflicting"))
        detail["reason"] = update.get("conflicting_reason")
        detail["output"] = {
            "result": update.get("is_conflicting"),
            "reason": update.get("conflicting_reason"),
        }
        if update.get("conflicting_reason"):
            why = str(update["conflicting_reason"])
    elif name == "share_documents":
        documents = [public_doc(doc) for doc in update.get("final_documents_fetched") or []]
        why = f"Returned {len(documents)} document(s)."
    elif name == "increment_iteration":
        detail["iteration"] = update.get("retry_count", detail["iteration"])
        why = f"Retry {detail['iteration']} of {detail['max_retries']}."
    elif name == "enrich_and_fetch_more_documents":
        question = as_text(update.get("further_questions")).strip()
        detail["query"] = question
        detail["output"] = question
        if question:
            why = question
    elif name == "ask_user":
        detail["query"] = update.get("further_questions")
        detail["output"] = {
            "question": update.get("interactive_question"),
            "answer": update.get("user_answer"),
            "search_query": update.get("further_questions"),
        }
    return {
        "seq": seq,
        "stage": name,
        "kind": kind,
        "action": action,
        "why": why,
        "documents": documents,
        "detail": detail,
    }


def asked_step(question_text: str, state: dict, seq: int) -> dict:
    return {
        "seq": seq,
        "stage": "ask_user",
        "kind": "decision",
        "action": "asked",
        "why": question_text,
        "documents": [public_doc(doc) for doc in state.get("final_documents_fetched") or []],
        "detail": {
            "iteration": state.get("retry_count") or 0,
            "max_retries": 3 if state.get("max_retries") is None else state.get("max_retries"),
            "query": question_text,
            "output": question_text,
        },
    }


def needs_user_message(question: str, top_k: int, state: dict, thread_id: str, prompt: str) -> dict:
    return {
        "type": "result",
        "question": question,
        "top_n": top_k,
        "status": "needs_user",
        "stop_reason": "Answer the question to run another pass.",
        "answer": prompt,
        "clarification": prompt,
        "thread_id": thread_id,
        "documents": [public_doc(doc) for doc in state.get("final_documents_fetched") or []],
    }


def _chosen_documents(state: dict) -> list:
    for key in ("final_documents_fetched", "re_ranker", "documents_fetched"):
        docs = state.get(key) or []
        if isinstance(docs, list) and docs:
            return docs
    return []


def result_message(question: str, top_k: int, state: dict) -> dict:
    documents = [public_doc(doc) for doc in _chosen_documents(state)]
    if top_k and len(documents) > top_k:
        documents = documents[:top_k]
    conflicting = coerce_bool(state.get("is_conflicting"))
    reason = state.get("conflicting_reason") or ""
    if not documents:
        status = "no_documents"
        stop = reason or "The run finished without documents."
        answer = stop
    elif conflicting:
        status = "caveated"
        stop = reason or "A conflict remained, so the ranked documents were returned."
        answer = stop
    else:
        status = "answered"
        stop = reason or "No conflict remained. Returned the ranked documents."
        answer = stop
    return {
        "type": "result",
        "question": question,
        "top_n": top_k,
        "status": status,
        "stop_reason": stop,
        "answer": answer,
        "documents": documents,
    }


def parse_request(body: bytes) -> dict:
    try:
        payload = json.loads(body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Request body must be JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    thread_id = payload.get("thread_id")
    user_answer = payload.get("user_answer")
    if thread_id is not None or user_answer is not None:
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValueError("thread_id is required to continue")
        if not isinstance(user_answer, str) or not user_answer.strip():
            raise ValueError("user_answer is required")
        user_answer = user_answer.strip()
        if len(user_answer) > MAX_QUESTION:
            raise ValueError(f"user_answer must be {MAX_QUESTION} characters or fewer")
        return {"resume": True, "thread_id": thread_id.strip(), "user_answer": user_answer}
    question = payload.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question is required")
    question = question.strip()
    if len(question) > MAX_QUESTION:
        raise ValueError(f"question must be {MAX_QUESTION} characters or fewer")
    top_n = payload.get("top_n", 3)
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise ValueError("top_n must be an integer")
    if not 1 <= top_n <= 20:
        raise ValueError("top_n must be from 1 to 20")
    interactive = payload.get("interactive", False)
    if not isinstance(interactive, bool):
        raise ValueError("interactive must be a boolean")
    return {"resume": False, "question": question, "top_n": top_n, "interactive": interactive}


def public_error(exc: Exception) -> str:
    text = re.sub(r"postgres(?:ql)?://\S+", "postgresql://…", str(exc))
    return text[:500] or exc.__class__.__name__


def initial_state(question: str, top_k: int, interactive: bool = False) -> dict:
    return {
        "top_k": top_k,
        "messages": [],
        "user_question": question,
        "documents_fetched": [],
        "further_questions": "",
        "final_documents_fetched": [],
        "re_ranker": [],
        "tools_called": [],
        "user_question_entities": [],
        "document_entities": [],
        "relationships": {},
        "context": {},
        "is_conflicting": False,
        "conflicting_reason": "",
        "retry_count": 0,
        "max_retries": 3,
        "interactive": interactive,
        "interactive_question": "",
        "user_answer": "",
    }


class AskService:
    def __init__(self, app):
        self.app = app
        self._lock = threading.Lock()
        self._threads = {}
        self._seq = 0

    def stream(self, question: str, top_k: int, interactive: bool = False):
        thread_id = str(uuid.uuid4())
        self._threads[thread_id] = {"question": question, "top_k": top_k}
        config = {"configurable": {"thread_id": thread_id}}
        return self._run(initial_state(question, top_k, interactive), config, thread_id)

    def resume(self, thread_id: str, user_answer: str):
        if thread_id not in self._threads:
            raise ValueError("This run is no longer available. Start a new question.")
        from langgraph.types import Command

        config = {"configurable": {"thread_id": thread_id}}
        return self._run(Command(resume=user_answer), config, thread_id)

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _run(self, graph_input, config, thread_id: str):
        self._lock.acquire()
        events = queue.Queue()
        meta = self._threads[thread_id]

        def worker():
            state = {}
            try:
                for chunk in self.app.stream(graph_input, config, stream_mode="updates"):
                    if not isinstance(chunk, dict):
                        continue
                    for name, update in chunk.items():
                        if not isinstance(name, str) or name.startswith("__"):
                            continue
                        if isinstance(update, dict):
                            state.update(update)
                        events.put({
                            "type": "step",
                            "step": project_update(name, update, state, self._next_seq()),
                        })
                snapshot = self.app.get_state(config)
                streamed = dict(state)
                values = getattr(snapshot, "values", None) or state
                if isinstance(values, dict):
                    state = {**streamed, **values}
                    for key in ("final_documents_fetched", "re_ranker", "documents_fetched"):
                        if not state.get(key) and streamed.get(key):
                            state[key] = streamed[key]
                interrupts = list(getattr(snapshot, "interrupts", ()) or ())
                if interrupts:
                    prompt = getattr(interrupts[0], "value", "") or ""
                    prompt = prompt if isinstance(prompt, str) else str(prompt)
                    events.put({
                        "type": "step",
                        "step": asked_step(prompt, state, self._next_seq()),
                    })
                    events.put(needs_user_message(
                        meta["question"], meta["top_k"], state, thread_id, prompt,
                    ))
                else:
                    events.put(result_message(meta["question"], meta["top_k"], state))
            except Exception as exc:
                message = public_error(exc)
                print(f"[harmony-api] run failed: {message}", flush=True)
                events.put({"type": "error", "error": message})
            finally:
                events.put(None)

        threading.Thread(target=worker, daemon=True).start()
        try:
            while True:
                item = events.get()
                if item is None:
                    break
                yield item
        finally:
            self._lock.release()


class HarmonyApiHandler(BaseHTTPRequestHandler):
    service: AskService | None = None
    protocol_version = "HTTP/1.1"

    def do_OPTIONS(self):
        self._cors(204)
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            self._json(200, {"status": "ok"})
            return
        self._json(404, {"error": "Not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/ask":
            self._json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > 64_000:
            self._json(400, {"error": "Request body is too large"})
            return
        try:
            parsed = parse_request(self.rfile.read(length))
            if parsed["resume"]:
                items = self.service.resume(parsed["thread_id"], parsed["user_answer"])
            else:
                items = self.service.stream(parsed["question"], parsed["top_n"], parsed["interactive"])
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
            return
        self._cors(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for item in items:
                payload = (json.dumps(item, ensure_ascii=False, default=str) + "\n").encode("utf-8")
                self._chunk(payload)
            self._chunk(b"")
        except (BrokenPipeError, ConnectionResetError):
            return

    def _chunk(self, payload: bytes) -> None:
        self.wfile.write(f"{len(payload):X}\r\n".encode("ascii"))
        self.wfile.write(payload)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._cors(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _cors(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Max-Age", "600")

    def log_message(self, fmt, *args):
        print(f"[harmony-api] {self.address_string()} {fmt % args}")


def build_service() -> AskService:
    from graph import Graph

    return AskService(Graph().compile())


def serve(host: str = HOST, port: int = PORT) -> None:
    HarmonyApiHandler.service = build_service()
    server = ThreadingHTTPServer((host, port), HarmonyApiHandler)
    print(f"Harmony RAG API on http://{host}:{port}", flush=True)
    print('POST /api/ask  {"question": "...", "top_n": 3}  streams each graph step, then asks for an answer', flush=True)
    server.serve_forever()


if __name__ == "__main__":
    serve()
