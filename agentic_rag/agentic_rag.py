import json
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import os


class AgenticGraphRAG:
    """
    Baseline Module 2: Agentic GraphRAG over PostgreSQL (pgvector) + Apache AGE.
    Answers the question with explicit inline [doc_id] citations and returns
    the exact selected rows (text + metadata) used for synthesis.
    """

    def __init__(
        self,
        db_dsn: str,
        graph_name: str = "scope_graph",
        llm_model: str = "qwen3-8k:latest",
        embedding_model: str = "all-MiniLM-L6-v2",
        base_url: str = os.getenv("BASE_URL", "http://localhost:11434/v1"),
        api_key: str = os.getenv("API_KEY", "ollama"),
        max_steps: int = 3,
    ):
        self.db_dsn = db_dsn
        self.graph_name = graph_name
        self.llm_model = llm_model
        self.max_steps = max_steps
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.embedder = SentenceTransformer(embedding_model)

    def _tool_vector_search(self, query_text: str, top_k: int = 4) -> list:
        vec = self.embedder.encode(query_text, normalize_embeddings=True)
        emb = [float(x) for x in vec]

        with psycopg.connect(self.db_dsn) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT doc_id, citation, inferred_topic, extracted_scopes, raw_text,
                           1 - (embedding <=> %s::vector) AS score
                    FROM public.raw_documents
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (emb, emb, top_k),
                )
                rows = cur.fetchall()

        results = []
        for r in rows:
            doc_id, citation, topic, scopes, raw_text, score = r
            results.append({
                "doc_id": doc_id,
                "citation": citation,
                "topic": topic,
                "scopes": scopes,
                "raw_text": raw_text,
                "retrieval_method": "vector_search",
                "score": round(float(score), 4),
            })
        return results

    def _tool_graph_expand(self, seed_doc_ids: list, limit: int = 3) -> list:
        if not seed_doc_ids:
            return []

        with psycopg.connect(self.db_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("LOAD 'age';")
                cur.execute("SET search_path = ag_catalog, '$user', public;")

                cypher_q = f"""
                SELECT * FROM cypher('{self.graph_name}', $$
                    MATCH (d:Document)-[:HAS_SCOPE]->(s:ScopeAttribute)<-[:HAS_SCOPE]-(neighbor:Document)
                    WHERE d.doc_id IN {json.dumps(seed_doc_ids)}
                      AND neighbor.doc_id <> d.doc_id
                    RETURN DISTINCT neighbor.doc_id AS doc_id
                    LIMIT {limit}
                $$) AS (doc_id agtype);
                """
                cur.execute(cypher_q)
                neighbor_ids = [str(next(iter(row))).strip('"') for row in cur.fetchall()]

                if not neighbor_ids:
                    return []

                cur.execute(
                    """
                    SELECT doc_id, citation, inferred_topic, extracted_scopes, raw_text
                    FROM public.raw_documents
                    WHERE doc_id = ANY(%s);
                    """,
                    (neighbor_ids,),
                )
                rows = cur.fetchall()

        results = []
        for r in rows:
            doc_id, citation, topic, scopes, raw_text = r
            results.append({
                "doc_id": doc_id,
                "citation": citation,
                "topic": topic,
                "scopes": scopes,
                "raw_text": raw_text,
                "retrieval_method": "graph_expand",
                "score": 0.0,
            })
        return results

    def answer_question(self, question_text: str) -> dict:
        selected_rows_map = {}

        # Step 1: Initial vector search
        initial_hits = self._tool_vector_search(question_text, top_k=4)
        for doc in initial_hits:
            selected_rows_map[doc["doc_id"]] = doc

        # Step 2..N: Agentic planning loop
        for _ in range(2, self.max_steps + 1):
            summary_of_found = "\n".join(
                f"- [{d['doc_id']}] {d['citation']} (Topic: {d['topic']}, Scopes: {json.dumps(d['scopes'])})"
                for d in selected_rows_map.values()
            )
            plan_prompt = f"""You are a GraphRAG retrieval agent answering a regulatory question.
Question: {question_text}

Documents retrieved so far:
{summary_of_found}

Decide your next action:
- "expand_graph": Traverse shared ScopeAttribute edges in the graph from current documents to find related regulations.
- "refine_search": Run another semantic search with a refined sub-query.
- "finish": You have enough context to answer the question.

Return strictly valid JSON:
{{"action": "expand_graph" | "refine_search" | "finish", "refined_query": "optional search query"}}"""

            plan_resp = self.client.chat.completions.create(
                model=self.llm_model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": "Output valid JSON decision only."},
                    {"role": "user", "content": plan_prompt},
                ],
            )
            decision = json.loads(next(iter(plan_resp.choices)).message.content)
            action = decision.get("action", "finish")

            if action == "expand_graph":
                neighbors = self._tool_graph_expand(list(selected_rows_map.keys()), limit=3)
                for doc in neighbors:
                    if doc["doc_id"] not in selected_rows_map:
                        selected_rows_map[doc["doc_id"]] = doc
            elif action == "refine_search":
                sub_q = decision.get("refined_query") or question_text
                more_hits = self._tool_vector_search(sub_q, top_k=3)
                for doc in more_hits:
                    if doc["doc_id"] not in selected_rows_map:
                        selected_rows_map[doc["doc_id"]] = doc
            else:
                break

        selected_rows = list(selected_rows_map.values())

        # Final Answer Synthesis with mandatory [doc_id] inline citations
        context_block = "\n\n---\n\n".join(
            f"[DOC_ID: {d['doc_id']}]\n"
            f"Citation: {d['citation']}\n"
            f"Scopes: {json.dumps(d['scopes'])}\n"
            f"Text:\n{d['raw_text'][:1800]}"
            for d in selected_rows
        )

        synth_prompt = f"""Answer the user's regulatory question directly and thoroughly using ONLY the retrieved documents below.

CRITICAL CITATION RULE:
- Every claim, rule, number, or requirement in your answer MUST include an inline citation using the exact document ID in brackets, like [REG-001-US25-1005.10] or [REG-095-EU-32016R0679].
- Also include the human-readable citation alongside the doc_id where helpful (e.g., "Under 12 CFR Sec 1005.10 [REG-001-US25-1005.10], ...").
- At the end of your response, include a "Sources Cited:" list mapping each used [doc_id] to its citation.

Question: {question_text}

Retrieved Documents:
{context_block}"""

        final_resp = self.client.chat.completions.create(
            model=self.llm_model,
            temperature=0.1,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise regulatory compliance assistant. Always cite exact [doc_id] tags inline for every factual statement.",
                },
                {"role": "user", "content": synth_prompt},
            ],
        )
        answer_text = next(iter(final_resp.choices)).message.content.strip()

        return {
            "answer": answer_text,
            "cited_doc_ids": [d["doc_id"] for d in selected_rows],
            "selected_rows": selected_rows,
        }
