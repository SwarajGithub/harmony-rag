import ast
import os
import re
import psycopg
import logging
import json

class DB_Operations:

    def __init__(self, is_age_enabled: bool = False):
        self.dbname=os.environ.get("DB_NAME")
        self.user=os.environ.get("DB_USER")
        self.password=os.environ.get("DB_PASSWORD") or os.environ.get("DB_PASS")
        self.port=os.environ.get("DB_PORT")
        self.host=os.environ.get("DB_HOST")
        self.is_age_enabled = is_age_enabled

        db_config = {
            "dbname": self.dbname,
            "user": self.user,
            "password": self.password,
            "host": self.host,
            "port": self.port,
        }

        self.conn = psycopg.connect(**db_config)
        if is_age_enabled:
            self._enable_age()

    def _enable_age(self):
        # LOAD and search_path are session settings. Keep this connection open
        # so later inserts still see Apache AGE. create_graph cannot run inside
        # a transaction block, so the setup itself is autocommit.
        self.conn.autocommit = True
        try:
            self.conn.execute("LOAD 'age';")
            # public comes first so application tables are not shadowed by
            # the copy that was created in ag_catalog. AGE functions stay visible.
            self.conn.execute("SET search_path = public, ag_catalog;")
            with self.conn.cursor() as cursor:
                cursor.execute(
                    "SELECT 1 FROM ag_catalog.ag_graph WHERE name = %s",
                    ("rag_graph",),
                )
                if cursor.fetchone() is None:
                    cursor.execute("SELECT create_graph('rag_graph');")
                    cursor.fetchone()
        finally:
            self.conn.autocommit = False

    def get_from_db(self, query_vector, query, candidate_pool_limit: int = 3):
        try:
            with self.conn.cursor() as cursor:
                # We query the Top 50 vectors and Top 50 keywords, fusing their ranks seamlessly
                rrf_query = """
                WITH vector_matches AS (
                    SELECT doc_id, citation, raw_text, inferred_topic, extracted_scopes,
                           ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) as rank
                    FROM public.raw_documents
                    LIMIT %s
                )
                SELECT 
                    COALESCE(v.doc_id) as doc,
                    COALESCE(v.citation) as citation,
                    COALESCE(v.raw_text) as raw_text,
                    COALESCE(v.inferred_topic) as inferred_topic,
                    COALESCE(v.extracted_scopes) as extracted_scopes,
                    (COALESCE(1.0 / (60 + v.rank), 0.0)) as rrf_score
                FROM vector_matches v
                ORDER BY rrf_score DESC
                LIMIT %s;
                """
                cursor.execute(rrf_query, (str(query_vector), candidate_pool_limit * 3, candidate_pool_limit))
                rows = cursor.fetchall()

            results = []
            for row in rows:
                results.append({
                    "doc_id": row[0],
                    "citation": row[1],
                    "raw_text": row[2],
                    "inferred_topic": row[3],
                    "extracted_scopes": row[4],
                    "rrf_score": float(row[5])
                })
        except Exception as e:
            print(e)

        return results

    def query_graph(self, chunk_ids_str):
        cypher_query = f"""
                        SELECT * FROM cypher('rag_graph', $$
                            MATCH (a:Entity)-[r]->(b:Entity)
                            WHERE r.source_chunk_id IN [{chunk_ids_str}]
                            RETURN a.name, type(r), b.name
                        $$) as (source_node agtype, rel_type agtype, target_node agtype);
                    """
        graph_contexts = []
        try:
            with self.conn.cursor() as cursor:
                cursor.execute(cypher_query)
                graph_edges = cursor.fetchall()
                for edge in graph_edges:
                    graph_contexts.append(f"Fact: ({edge[0]}) --[{edge[1]}]--> ({edge[2]})")
            return graph_contexts
        except Exception as e:
            print(f"Graph traversal skipped or met schema error: {e}")
        finally:
            self.conn.close()


def loads_model_json(text):
    if not isinstance(text, str):
        return text
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    starts = [index for index in (cleaned.find("{"), cleaned.find("[")) if index >= 0]
    if not starts:
        raise json.JSONDecodeError("No JSON value", cleaned, 0)
    start = min(starts)
    closing = "}" if cleaned[start] == "{" else "]"
    end = cleaned.rfind(closing)
    snippet = cleaned[start:end + 1] if end >= start else cleaned[start:]
    snippet = re.sub(r"\bTrue\b", "true", snippet)
    snippet = re.sub(r"\bFalse\b", "false", snippet)
    snippet = re.sub(r"\bNone\b", "null", snippet)
    snippet = re.sub(r'([{\[,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', snippet)
    snippet = re.sub(r",\s*([}\]])", r"\1", snippet)
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        pythonish = (
            snippet.replace("true", "True").replace("false", "False").replace("null", "None")
        )
        return ast.literal_eval(pythonish)


def call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 1024):
    from openai import OpenAI
    client = OpenAI(base_url=os.getenv("BASE_URL", "http://localhost:11434/v1"),
                    api_key=os.getenv("API_KEY", "ollama"),
                    )

    response = client.chat.completions.create(
        model=os.environ.get("MODEL_NAME"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_tokens=max_tokens,
        extra_body={"think": False}
    )
    res = (response.choices[0].message.content or "").strip()
    trace_llm_call = os.environ.get("TRACE_LLM_CALL", False)
    if trace_llm_call:
        print(f"System prompt {system_prompt}")
        print(f"User prompt {user_prompt}")
        print()
        print(f"Response {res}")
    return res


def _invoke_tool_calls(message, tools_by_name) -> list:
    raw_calls = list(message.tool_calls or [])
    if not raw_calls:
        raw_calls = _tool_calls_in_text(message.content or "")
    tools_called = []
    for tool_call in raw_calls:
        if isinstance(tool_call, dict):
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("arguments") or {}
        else:
            tool_name = tool_call.function.name
            tool_args = tool_call.function.arguments or "{}"
        if isinstance(tool_args, str):
            tool_args = json.loads(tool_args or "{}")
        if tool_name in tools_by_name:
            tools_called.append({
                "name": tool_name,
                "tool_response": tools_by_name[tool_name].invoke(tool_args),
            })
    return tools_called


def _tool_calls_in_text(content: str) -> list:
    calls = []
    seen = set()
    for match in re.finditer(r'"(?:name|tool)"\s*:\s*"([^"]+)"', content):
        name = match.group(1)
        if name in seen:
            continue
        seen.add(name)
        calls.append({"name": name, "arguments": {}})
    return calls


def call_llm_with_tools(system_prompt: str, user_prompt: str, tools, max_tokens: int = 1024):
    from openai import OpenAI
    from langchain_core.utils.function_calling import convert_to_openai_tool


    client = OpenAI(base_url=os.getenv("BASE_URL", "http://localhost:11434/v1"),
                    api_key=os.getenv("API_KEY", "ollama"),
                    )

    tools_by_name = {t.name: t for t in tools}
    openai_tools = [convert_to_openai_tool(t) for t in tools]

    response = client.chat.completions.create(
        model=os.environ.get("MODEL_NAME"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        tools=openai_tools,
        tool_choice='auto',
        temperature=0.1,
        max_tokens=max_tokens,
        extra_body={"think": False}
    )
    message = response.choices[0].message
    tools_called = _invoke_tool_calls(message, tools_by_name)

    trace_llm_call = os.environ.get("TRACE_LLM_CALL", False)
    if trace_llm_call:
        print(f"System prompt {system_prompt}")
        print(f"User prompt {user_prompt}")
        print()
        print(f"Response {tools_called}")
    return tools_called



from dotenv import load_dotenv

load_dotenv()

# Configure root logger to display INFO and above
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

class Logger(object):

    def is_debug_enabled(self):
        return os.environ.get("DEBUG", False)

    def log_debug(self, prefix, msg):
        if self.is_debug_enabled():
            logging.log(logging.DEBUG, f"[{prefix}]: {msg}")

    def log_info(self, prefix, msg):
        logging.log(logging.INFO, f"[{prefix}]: {msg}")

    def log_error(self, prefix, msg):
        logging.log(logging.ERROR, f"[{prefix}]: {msg}")

    def log_warning(self, prefix, msg):
        logging.log(logging.WARNING, f"[{prefix}]: {msg}")
