import os
import json
import psycopg
from pgvector.psycopg import register_vector
from openai import OpenAI
from sentence_transformers import SentenceTransformer


class DatabaseSchemaManager:

    def __init__(self, db_dsn: str, graph_name: str = "scope_graph", embedding_dim: int = 384):
        self.db_dsn = db_dsn
        self.graph_name = graph_name
        self.embedding_dim = embedding_dim

    def initialize(self, reset: bool = True):
        with psycopg.connect(self.db_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute("CREATE EXTENSION IF NOT EXISTS age;")
                cur.execute("LOAD 'age';")
                cur.execute("SET search_path = ag_catalog, '$user', public;")

                if reset:
                    cur.execute("DROP TABLE IF EXISTS public.raw_documents CASCADE;")

                cur.execute(
                    "SELECT count(*) FROM ag_catalog.ag_graph WHERE name = %s;",
                    (self.graph_name,),
                )
                row = cur.fetchone()
                count = next(iter(row)) if row else 0
                exists = count > 0

                if reset and exists:
                    cur.execute(f"SELECT drop_graph('{self.graph_name}', true);")
                    exists = False

                if not exists:
                    cur.execute(f"SELECT create_graph('{self.graph_name}');")

                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS public.raw_documents (
                        doc_id VARCHAR(100) PRIMARY KEY,
                        citation TEXT NOT NULL,
                        raw_text TEXT NOT NULL,
                        inferred_topic TEXT NOT NULL,
                        extracted_scopes JSONB NOT NULL,
                        embedding VECTOR({self.embedding_dim})
                    );
                """)

                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_raw_docs_embedding
                    ON public.raw_documents USING hnsw (embedding vector_cosine_ops);
                """)
            conn.commit()
        print(f"[SchemaManager] Initialized tables ({self.embedding_dim}-dim) and AGE graph '{self.graph_name}'.")


class RawDocumentExtractor:
    """
    Processes raw unstructured text with NO prior cluster labels or fixed ontology.
    Compatible with local Ollama (OpenAI-compatible endpoint) or cloud OpenAI.
    """

    def __init__(
        self,
        llm_model: str = "qwen3-8k:latest",
        embedding_model: str = "all-MiniLM-L6-v2",
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.llm_model = llm_model
        self.embedding_model = SentenceTransformer(embedding_model)

    def extract_from_text(self, doc_id: str, citation: str, raw_text: str) -> dict:
        prompt = f"""Analyze this regulatory text with NO prior metadata assumptions.
1. Identify a concise, canonical 'topic' (3-7 words describing the core rule or subject).
2. Extract any implicit or explicit applicability 'scopes' mentioned in the text as a flat JSON dictionary of string key-value pairs (e.g., jurisdiction, statutory_authority, effective_or_amendment_date, entity_type, threshold). Look closely at statutory citations (like U.S.C., CFR, EU Regulation numbers), dates, and covered entities inside the text.

Return strictly valid JSON:
{{"topic": "...", "scopes": {{"key": "value"}}}}

Text:
{raw_text[:3000]}"""

        resp = self.client.chat.completions.create(
            model=self.llm_model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are a legal scope extraction engine. Output valid JSON only."},
                {"role": "user", "content": prompt},
            ],
        )
        first_choice = next(iter(resp.choices))
        parsed = json.loads(first_choice.message.content)

        topic = str(parsed.get("topic", "General Regulation")).strip()
        raw_scopes = parsed.get("scopes", {})
        clean_scopes = {
            str(k).strip().lower(): str(v).strip()
            for k, v in raw_scopes.items()
            if v and str(v).strip().lower() not in ("none", "null", "n/a", "unknown")
        }

        vec = self.embedding_model.encode(raw_text[:4000], normalize_embeddings=True)
        embedding = [float(x) for x in vec]

        return {
            "doc_id": doc_id,
            "citation": citation,
            "raw_text": raw_text,
            "inferred_topic": topic,
            "extracted_scopes": clean_scopes,
            "embedding": embedding,
        }


class HybridGraphRepository:

    def __init__(self, db_dsn: str, graph_name: str = "scope_graph"):
        self.db_dsn = db_dsn
        self.graph_name = graph_name

    def save_document_and_graph(self, record: dict):
        with psycopg.connect(self.db_dsn) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                # 1. Insert / Upsert into PostgreSQL + pgvector
                cur.execute("""
                    INSERT INTO public.raw_documents (
                        doc_id, citation, raw_text, inferred_topic, extracted_scopes, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (doc_id) DO UPDATE SET
                        citation = EXCLUDED.citation,
                        raw_text = EXCLUDED.raw_text,
                        inferred_topic = EXCLUDED.inferred_topic,
                        extracted_scopes = EXCLUDED.extracted_scopes,
                        embedding = EXCLUDED.embedding;
                """, (
                    record["doc_id"],
                    record["citation"],
                    record["raw_text"],
                    record["inferred_topic"],
                    json.dumps(record["extracted_scopes"]),
                    record["embedding"],
                ))

                # 2. Populate Apache AGE Graph:
                #    (:Topic) <-[:BELONGS_TO]- (:Document) -[:HAS_SCOPE]-> (:ScopeAttribute)
                cur.execute("LOAD 'age';")
                cur.execute("SET search_path = ag_catalog, '$user', public;")

                cypher_cmds = [
                    f"MERGE (t:Topic {{name: {json.dumps(record['inferred_topic'])}}})",
                    f"MERGE (d:Document {{doc_id: {json.dumps(record['doc_id'])}}})",
                    f"SET d.citation = {json.dumps(record['citation'])}",
                    "MERGE (d)-[:BELONGS_TO]->(t)",
                ]

                for idx, (scope_key, scope_val) in enumerate(record["extracted_scopes"].items()):
                    alias = f"s{idx}"
                    cypher_cmds.append(
                        f"MERGE ({alias}:ScopeAttribute {{key: {json.dumps(scope_key)}, value: {json.dumps(scope_val)}}})"
                    )
                    cypher_cmds.append(
                        f"MERGE (d)-[:HAS_SCOPE {{attribute: {json.dumps(scope_key)}}}]->({alias})"
                    )

                full_cypher = f"SELECT * FROM cypher('{self.graph_name}', $$ {' '.join(cypher_cmds)} $$) AS (v agtype);"
                cur.execute(full_cypher)

            conn.commit()



class IngestionPipeline:

    def __init__(self, db_dsn: str, graph_name: str = "scope_graph"):
        self.schema_manager = DatabaseSchemaManager(db_dsn=db_dsn, graph_name=graph_name)
        self.extractor = RawDocumentExtractor(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))
        self.repository = HybridGraphRepository(db_dsn=db_dsn, graph_name=graph_name)

    @staticmethod
    def load_raw_documents(dataset_path: str) -> list:
        """Flattens downloaded JSON into raw (doc_id, citation, raw_text) items—stripping all prior cluster/anchor tags."""
        with open(dataset_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        flat_docs = []
        seen_ids = set()
        for cluster in raw_data:
            for ch in cluster.get("chunks", ()):
                did = ch["chunk_id"]
                if did not in seen_ids:
                    seen_ids.add(did)
                    flat_docs.append({
                        "doc_id": did,
                        "citation": ch["citation"],
                        "raw_text": ch["text"],
                    })
        return flat_docs

    def run(self, dataset_path: str, limit: int = None):
        # Step 1: Create DB tables & AGE graph
        self.schema_manager.initialize()

        # Step 2: Load raw unstructured texts (no prior labels)
        raw_docs = self.load_raw_documents(dataset_path)
        if limit:
            raw_docs = raw_docs[:limit]
        print(f"[Pipeline] Loaded {len(raw_docs)} raw documents for blind ingestion.")

        # Step 3 & 4: Extract from raw text -> Save to Postgres + Populate Graph
        for idx, item in enumerate(raw_docs, start=1):
            try:
                processed = self.extractor.extract_from_text(
                    doc_id=item["doc_id"],
                    citation=item["citation"],
                    raw_text=item["raw_text"],
                )
                print(f"Processed {idx} of {len(raw_docs)}.")
                self.repository.save_document_and_graph(processed)
                print(f"  [{idx}/{len(raw_docs)}] Ingested {item['doc_id']} | Topic: '{processed['inferred_topic']}' | Scopes: {processed['extracted_scopes']}")
            except Exception as exc:
                print(f"  [ERROR] Failed {item['doc_id']}: {exc}")
                print("[Pipeline] Module 1 ingestion complete.")


if __name__ == "__main__":
    print("Main execution started...")
    DB_DSN = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag_research")
    print("[IngestionPipeline] Initializing...")
    pipeline = IngestionPipeline(db_dsn=DB_DSN, graph_name="scope_graph")
    print("[IngestionPipeline] Ingesting raw documents.")
    pipeline.run(dataset_path="../download/dataset/regulatory_clusters.json")