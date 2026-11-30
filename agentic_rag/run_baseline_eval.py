import os
import json
import time
from agentic_rag import AgenticGraphRAG

DB_DSN = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag_research")
QUESTIONS_FILE = "../dataset/benchmark_questions_ambiguous.json"
BASELINE_OUTPUT_FILE = f"../results/baseline_agentic_answers_10_.json"


class BaselineEvaluationRunner:
    """Main class that iterates through benchmark questions 1-by-1 and writes results after every question."""

    def __init__(self, db_dsn: str, questions_path: str, output_path: str):
        self.questions_path = questions_path
        self.output_path = output_path
        self.rag = AgenticGraphRAG(db_dsn=db_dsn, graph_name="scope_graph")

    def _flush_to_disk(self, results: list):
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())

    def run(self, limit: int = None):
        with open(self.questions_path, "r", encoding="utf-8") as f:
            questions = json.load(f)

        if limit:
            questions = questions[:limit]

        results = []
        print(f"[BaselineRunner] Running AgenticGraphRAG on {len(questions)} questions...")

        for idx, q_obj in enumerate(questions, start=1):
            q_num = q_obj["question"]
            q_text = q_obj["text"]
            print(f"\n[{idx}/{len(questions)}] Q{q_num}: {q_text}")

            t0 = time.time()
            try:
                rag_out = self.rag.answer_question(q_text)
                elapsed = round(time.time() - t0, 2)

                record = {
                    "question": q_num,
                    "text": q_text,
                    "query_type": q_obj.get("query_type", "unknown"),
                    "expected_doc_ids": q_obj.get("expected_doc_ids", []),
                    "gold_answer": q_obj.get("gold_answer", ""),
                    "baseline_answer": rag_out["answer"],
                    "cited_doc_ids": rag_out["cited_doc_ids"],
                    "selected_rows": rag_out["selected_rows"],
                    "latency_sec": elapsed,
                }
                results.append(record)
                self._flush_to_disk(results)
                print(f"  -> Saved Q{q_num} to {self.output_path} ({elapsed}s | Docs: {rag_out['cited_doc_ids']})")
            except Exception as exc:
                print(f"  [ERROR] Failed Q{q_num}: {exc}")

        print(f"\n[BaselineRunner] Done! Total saved answers: {len(results)} -> {self.output_path}")


if __name__ == "__main__":
    for range in (0,3):
        BASELINE_OUTPUT_FILE = f"../results/baseline_agentic_answers_ambiguous_{range}.json"
        runner = BaselineEvaluationRunner(
            db_dsn=DB_DSN,
            questions_path=QUESTIONS_FILE,
            output_path=BASELINE_OUTPUT_FILE,
        )
        runner.run()
