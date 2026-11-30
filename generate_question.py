import os
import re
import json
import argparse
import difflib
from collections import Counter, defaultdict

import psycopg
from pgvector.psycopg import register_vector
from openai import OpenAI

DB_DSN = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag_research")
QUESTIONS_FILE = "dataset/benchmark_questions.json"
AMBIGUOUS_QUESTIONS_FILE = "dataset/benchmark_questions_ambiguous.json"

TIME_ID = re.compile(r"^(REG-\d+)-US(19|25)-(.+)$")
STATE_ID = re.compile(r"^(REG-\d+)-(US-[A-Z]{2})-.+$")
STATE_NAMES = {
    "US-CA": "California", "US-TX": "Texas", "US-NY": "New York", "US-FL": "Florida",
    "US-IL": "Illinois", "US-CO": "Colorado", "US-WA": "Washington",
    "US-MA": "Massachusetts", "US-VA": "Virginia", "US-NJ": "New Jersey",
}
STOPWORDS = {
    "about", "after", "again", "which", "their", "there", "these", "those", "under",
    "other", "shall", "would", "could", "should", "being", "where", "while", "within",
    "without", "between", "through", "during", "before", "above", "below", "from",
    "with", "that", "this", "have", "been", "were", "will", "such", "into", "than",
    "then", "them", "they", "your", "also", "only", "over", "each", "when", "what",
    "section", "pursuant", "including", "applicable", "required", "requirement",
}


class BenchmarkQuestionGenerator:

    def __init__(
        self,
        db_dsn: str,
        llm_model: str = os.getenv("MODEL_ID", "qwen3-8k:latest"),
        base_url: str = os.getenv("BASE_URL", "http://localhost:11434/v1"),
        api_key: str = os.getenv("API_KEY", "ollama"),
    ):
        self.db_dsn = db_dsn
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.llm_model = llm_model

    def fetch_document_pairs(self, limit: int = 100) -> list:

        with psycopg.connect(self.db_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT doc_id, citation, inferred_topic, extracted_scopes, raw_text
                    FROM public.raw_documents
                    ORDER BY doc_id ASC;
                """)
                rows = cur.fetchall()

        pairs = []
        total = len(rows)
        if total < 2:
            return pairs

        for i in range(min(limit, total)):
            doc_a = rows[i]
            doc_b = rows[(i + 1) % total]
            pairs.append((doc_a, doc_b))
        return pairs

    def create_question_item(self, q_num: int, doc_a: tuple, doc_b: tuple) -> dict:
        id_a, cite_a, topic_a, scopes_a, text_a = doc_a
        id_b, cite_b, topic_b, scopes_b, text_b = doc_b

        # Alternate between ambiguous (multi-perspective) and scoped (single/partial) queries
        mode = "ambiguous" if q_num % 2 == 1 else "scoped"

        prompt = f"""You are creating a benchmark question for evaluating a regulatory RAG system.
Mode: {mode}
- If mode is 'ambiguous': Write a natural user question about the core rule/obligation WITHOUT mentioning the jurisdiction, year, or specific section number (so multiple regulations could apply).
- If mode is 'scoped': Write a natural user question that explicitly specifies ONE jurisdiction, year, or entity role from Document A.

Document A ({cite_a} | Topic: {topic_a} | Scopes: {json.dumps(scopes_a)}):
{text_a[:1200]}

Document B ({cite_b} | Topic: {topic_b} | Scopes: {json.dumps(scopes_b)}):
{text_b[:1200]}

Return strictly valid JSON:
{{"text": "Your question here?", "gold_answer": "Concise factual reference answer grounded in the applicable document(s)."}}"""

        resp = self.client.chat.completions.create(
            model=self.llm_model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Output valid JSON with keys 'text' and 'gold_answer' only."},
                {"role": "user", "content": prompt},
            ],
        )
        first_choice = next(iter(resp.choices))
        parsed = json.loads(first_choice.message.content)

        expected_ids = [id_a, id_b] if mode == "ambiguous" else [id_a]

        return {
            "question": q_num,
            "text": str(parsed.get("text", f"What are the requirements under {topic_a}?")).strip(),
            "query_type": mode,
            "expected_doc_ids": expected_ids,
            "gold_answer": str(parsed.get("gold_answer", "")).strip(),
        }

    def generate(self, target_count: int = 100, output_path: str = QUESTIONS_FILE):
        pairs = self.fetch_document_pairs(limit=target_count)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        questions = []

        for idx, (doc_a, doc_b) in enumerate(pairs, start=1):
            try:
                q_item = self.create_question_item(idx, doc_a, doc_b)
                questions.append(q_item)
                print(f"[{idx}/{len(pairs)}] ({q_item['query_type']}) {q_item['text']}")
            except Exception as exc:
                print(f"[WARN] Failed generating question {idx}: {exc}")

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(questions, f, indent=2, ensure_ascii=False)
        print(f"\nSaved {len(questions)} benchmark questions to {output_path}.")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _numbers(text: str) -> set:
    return set(re.findall(r"\d[\d,]*(?:\.\d+)?", text or ""))


def _content_delta(a: str, b: str) -> int:
    words = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    ca, cb = Counter(words(a)), Counter(words(b))
    return sum((ca - cb).values()) + sum((cb - ca).values())


def texts_conflict(a: str, b: str) -> bool:
    """Same provision, but the stored wording disagrees by more than a typo or a URL."""
    na, nb = _norm(a), _norm(b)
    if na == nb:
        return False
    strip_url = lambda s: _norm(re.sub(r"https?://\S+|[\w.+-]+@[\w.-]+", " ", s))
    if strip_url(na) == strip_url(nb):
        return False
    alnum = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower())
    if alnum(na) == alnum(nb):
        return False
    return _content_delta(na, nb) >= 8 or _numbers(na) != _numbers(nb)


def diff_quotes(a: str, b: str, limit: int = 700) -> tuple:
    """Largest changed line-hunk in each snapshot, with one neighboring line of context."""
    lines = lambda s: [_norm(ln) for ln in (s or "").splitlines() if _norm(ln)]
    la, lb = lines(a), lines(b)
    if not la or not lb:
        return "", ""
    matcher = difflib.SequenceMatcher(a=la, b=lb)
    best = None
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        pre_a = la[i1 - 1:i1] if i1 else []
        pre_b = lb[j1 - 1:j1] if j1 else []
        qa = " ".join(pre_a + la[i1:i2])[:limit]
        qb = " ".join(pre_b + lb[j1:j2])[:limit]
        score = len(qa) + len(qb)
        if best is None or score > best[0]:
            best = (score, qa, qb)
    if best is None or best[0] < 40:
        return "", ""
    return best[1], best[2]


def _cosine(u: list, v: list) -> float:
    dot = sum(x * y for x, y in zip(u, v))
    nu = sum(x * x for x in u) ** 0.5 or 1.0
    nv = sum(y * y for y in v) ** 0.5 or 1.0
    return dot / (nu * nv)


def _parse_vector(value) -> list:
    if isinstance(value, str):
        start, end = value.find("["), value.rfind("]")
        return [float(x) for x in value[start + 1:end].split(",") if x.strip()]
    return [float(x) for x in value]


class ContradictionQuestionGenerator:
    """
    Ambiguous questions whose two source texts disagree, kept only when the
    baseline vector search (MiniLM, top 4) returns both documents.
    """

    def __init__(
        self,
        db_dsn: str,
        llm_model: str = os.getenv("MODEL_ID", "qwen3-8k:latest"),
        embedding_model: str = "all-MiniLM-L6-v2",
        base_url: str = os.getenv("BASE_URL", "http://localhost:11434/v1"),
        api_key: str = os.getenv("API_KEY", "ollama"),
        state_cosine_min: float = 0.45,
    ):
        self.db_dsn = db_dsn
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.state_cosine_min = state_cosine_min
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=180)
        self._embedder = None

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.embedding_model)
        return self._embedder

    def fetch_documents(self) -> list:
        with psycopg.connect(self.db_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT doc_id, citation, inferred_topic, extracted_scopes, raw_text, embedding::text
                    FROM public.raw_documents
                    ORDER BY doc_id ASC;
                """)
                rows = cur.fetchall()
        docs = []
        for doc_id, citation, topic, scopes, raw_text, embedding in rows:
            docs.append({
                "doc_id": doc_id,
                "citation": citation,
                "topic": topic,
                "scopes": scopes or {},
                "raw_text": raw_text,
                "embedding": _parse_vector(embedding),
            })
        return docs

    def find_pairs(self, docs: list) -> list:
        time_groups = defaultdict(dict)
        clusters = defaultdict(list)
        for doc in docs:
            match = re.match(r"^(REG-\d+)", doc["doc_id"])
            if match:
                clusters[match.group(1)].append(doc)
            time_match = TIME_ID.match(doc["doc_id"])
            if time_match:
                time_groups[(time_match.group(1), time_match.group(3))][time_match.group(2)] = doc

        pairs = []
        for (_cluster, _section), versions in sorted(time_groups.items()):
            if "19" not in versions or "25" not in versions:
                continue
            older, newer = versions["19"], versions["25"]
            if not texts_conflict(older["raw_text"], newer["raw_text"]):
                continue
            quote_a, quote_b = diff_quotes(older["raw_text"], newer["raw_text"])
            if len(quote_a) + len(quote_b) < 40:
                continue
            pairs.append({
                "axis": "time",
                "doc_a": older,
                "doc_b": newer,
                "quote_a": quote_a,
                "quote_b": quote_b,
                "similarity": _cosine(older["embedding"], newer["embedding"]),
            })

        for cluster_id, members in sorted(clusters.items()):
            state_docs = []
            for doc in members:
                match = STATE_ID.match(doc["doc_id"])
                if match:
                    state_docs.append((match.group(2), doc))
            best = None
            for i, (geo_a, doc_a) in enumerate(state_docs):
                for geo_b, doc_b in state_docs[i + 1:]:
                    if geo_a == geo_b:
                        continue
                    similarity = _cosine(doc_a["embedding"], doc_b["embedding"])
                    if best is None or similarity > best["similarity"]:
                        best = {
                            "axis": "geo",
                            "doc_a": doc_a,
                            "doc_b": doc_b,
                            "quote_a": _norm(doc_a["raw_text"])[:700],
                            "quote_b": _norm(doc_b["raw_text"])[:700],
                            "similarity": similarity,
                            "geos": (geo_a, geo_b),
                        }
            if best and best["similarity"] >= self.state_cosine_min:
                pairs.append(best)
        return pairs

    def _banned_tokens(self, pair: dict) -> list:
        banned = []
        for doc in (pair["doc_a"], pair["doc_b"]):
            banned.extend(re.findall(r"\d+\.\d+", doc["citation"]))
            banned.extend(re.findall(r"\b(?:19|20)\d{2}\b", doc["citation"]))
            banned.extend(re.findall(r"\b[A-Z]{1,3}\s?\d{2,}\b", doc["citation"]))
            banned.append(doc["doc_id"])
        if pair["axis"] == "geo":
            for geo in pair.get("geos", ()):
                name = STATE_NAMES.get(geo)
                if name:
                    banned.append(name)
        return banned

    def _question_leaks_scope(self, question: str, pair: dict) -> str:
        lowered = question.lower()
        for phrase in ("two versions", "both versions", "this duty"):
            if phrase in lowered:
                return phrase
        for token in self._banned_tokens(pair):
            if token.lower() in lowered:
                return token
        shared = self._shared_terms(pair)
        if shared and not any(term in lowered for term in shared):
            return "no shared duty term"
        return ""

    def _shared_terms(self, pair: dict) -> list:
        words = lambda s: [w for w in re.findall(r"[a-z]{6,}", s.lower()) if w not in STOPWORDS]
        counts = Counter(words(pair["quote_a"])) & Counter(words(pair["quote_b"]))
        return [word for word, _ in counts.most_common(8)]

    def _ask_model(self, prompt: str) -> dict:
        resp = self.client.chat.completions.create(
            model=self.llm_model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Output one JSON object with keys 'text' and 'gold_answer'."},
                {"role": "user", "content": prompt},
            ],
        )
        content = next(iter(resp.choices)).message.content.strip()
        content = re.sub(r"^```(?:json)?", "", content).strip()
        content = re.sub(r"```$", "", content).strip()
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, re.S)
            if not match:
                raise
            parsed = json.loads(match.group(0))
        return parsed

    def _prompt(self, pair: dict, previous: str = "", retrieved: list = None) -> str:
        doc_a, doc_b = pair["doc_a"], pair["doc_b"]
        retry = ""
        if previous:
            missed = [d["citation"] for d in (doc_a, doc_b)]
            got = ", ".join(retrieved or [])
            terms = ", ".join(self._shared_terms(pair)) or doc_a["topic"]
            retry = f"""
The previous question failed the retrieval check.
Previous question: {previous}
Vector search returned: {got}
Rewrite it so a search for this question returns BOTH sources.
Stay on the shared duty and use these shared terms: {terms}.
Do not name a year, section number, bill number, or jurisdiction.
Missed sources that must still be retrievable: {"; ".join(missed)}
"""
        return f"""Two regulatory texts impose different requirements for the same kind of duty.
Axis: {pair["axis"]}

Source A ({doc_a["citation"]}):
{pair["quote_a"]}

Source B ({doc_b["citation"]}):
{pair["quote_b"]}
{retry}
Write one natural question a person would ask about this duty.
The question must NOT mention a year, a CFR or bill number, a section number, or either jurisdiction.
gold_answer must state BOTH requirements separately and must copy both citation strings exactly.
Do not average the two requirements into one number.

Return JSON: {{"text": "question?", "gold_answer": "Under {doc_a["citation"]}, ... Under {doc_b["citation"]}, ..."}}"""

    def _gold_names_both(self, gold: str, pair: dict) -> bool:
        lowered = gold.lower()
        return pair["doc_a"]["citation"].lower() in lowered and pair["doc_b"]["citation"].lower() in lowered

    def vector_top4(self, question: str) -> list:
        vector = self.embedder.encode(question, normalize_embeddings=True)
        embedding = [float(x) for x in vector]
        with psycopg.connect(self.db_dsn) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT doc_id, citation, 1 - (embedding <=> %s::vector) AS score
                    FROM public.raw_documents
                    ORDER BY embedding <=> %s::vector
                    LIMIT 4;
                    """,
                    (embedding, embedding),
                )
                rows = cur.fetchall()
        return [
            {"doc_id": doc_id, "citation": citation, "score": round(float(score), 4)}
            for doc_id, citation, score in rows
        ]

    def build_question(self, pair: dict) -> dict:
        parsed = {}
        top = []
        for attempt in (1, 2):
            prompt = self._prompt(
                pair,
                previous=parsed.get("text", "") if attempt == 2 else "",
                retrieved=[hit["citation"] for hit in top] if attempt == 2 else None,
            )
            parsed = self._ask_model(prompt)
            question = str(parsed.get("text", "")).strip()
            gold = str(parsed.get("gold_answer", "")).strip()
            if not question or not gold:
                continue
            leak = self._question_leaks_scope(question, pair)
            if leak or not self._gold_names_both(gold, pair):
                print(f"    attempt {attempt} rejected (leak={leak!r}, gold_names_both={self._gold_names_both(gold, pair)})")
                continue
            top = self.vector_top4(question)
            found = {hit["doc_id"] for hit in top}
            needed = {pair["doc_a"]["doc_id"], pair["doc_b"]["doc_id"]}
            if needed <= found:
                ranks = {hit["doc_id"]: idx for idx, hit in enumerate(top, start=1)}
                return {
                    "text": question if question.endswith("?") else question + "?",
                    "query_type": "ambiguous",
                    "conflict_axis": pair["axis"],
                    "expected_doc_ids": [pair["doc_a"]["doc_id"], pair["doc_b"]["doc_id"]],
                    "conflicting_spans": [
                        {"doc_id": pair["doc_a"]["doc_id"], "citation": pair["doc_a"]["citation"], "quote": pair["quote_a"]},
                        {"doc_id": pair["doc_b"]["doc_id"], "citation": pair["doc_b"]["citation"], "quote": pair["quote_b"]},
                    ],
                    "gold_answer": gold,
                    "retrieval_check": {"both_in_top4": True, "top4": top, "ranks": ranks},
                }
            print(f"    attempt {attempt} missed top-4: got {[h['doc_id'] for h in top]}")
        return {}

    def discover(self) -> list:
        docs = self.fetch_documents()
        pairs = self.find_pairs(docs)
        print(f"{len(docs)} documents, {len(pairs)} contradiction pairs")
        for pair in pairs:
            print(
                f"  {pair['axis']:4} sim={pair['similarity']:.3f} "
                f"{pair['doc_a']['doc_id']} | {pair['doc_b']['doc_id']}"
            )
        return pairs

    def generate(self, output_path: str = AMBIGUOUS_QUESTIONS_FILE, limit: int = None):
        pairs = self.discover()
        if limit:
            pairs = pairs[:limit]
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        questions = []
        for idx, pair in enumerate(pairs, start=1):
            print(f"\n[{idx}/{len(pairs)}] {pair['doc_a']['citation']}  vs  {pair['doc_b']['citation']}")
            try:
                item = self.build_question(pair)
            except Exception as exc:
                print(f"  [WARN] {exc}")
                continue
            if not item:
                print("  dropped")
                continue
            item["question"] = len(questions) + 1
            questions.append(item)
            with open(output_path, "w", encoding="utf-8") as handle:
                json.dump(questions, handle, indent=2, ensure_ascii=False)
            print(f"  kept: {item['text']}")
        print(f"\nSaved {len(questions)} ambiguous questions to {output_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate ambiguous contradiction questions.")
    parser.add_argument("--discover", action="store_true", help="List contradiction pairs and exit.")
    parser.add_argument("--limit", type=int, default=None, help="Max pairs to try.")
    parser.add_argument("--output", default=AMBIGUOUS_QUESTIONS_FILE)
    parser.add_argument("--legacy", action="store_true", help="Run the original neighbor-pair generator.")
    args = parser.parse_args()
    if args.legacy:
        BenchmarkQuestionGenerator(db_dsn=DB_DSN).generate(target_count=100)
    elif args.discover:
        ContradictionQuestionGenerator(db_dsn=DB_DSN).discover()
    else:
        ContradictionQuestionGenerator(db_dsn=DB_DSN).generate(output_path=args.output, limit=args.limit)
