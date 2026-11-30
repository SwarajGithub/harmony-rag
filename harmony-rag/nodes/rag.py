import os
import numpy as np
from sentence_transformers import SentenceTransformer
from utils import DB_Operations, call_llm


def _local_model_dir(model_name: str) -> str:
    if os.path.isdir(model_name):
        return model_name
    repo = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    snapshots = os.path.expanduser(f"~/.cache/huggingface/hub/models--{repo.replace('/', '--')}/snapshots")
    if not os.path.isdir(snapshots):
        return model_name
    cached = sorted(path for path in os.listdir(snapshots) if os.path.isdir(os.path.join(snapshots, path)))
    if not cached:
        return model_name
    return os.path.join(snapshots, cached[-1])


class RAG:
    def __init__(self):
        model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self.embeddings = SentenceTransformer(_local_model_dir(model_name), local_files_only=True)

    def fetch_documents(self, question, top_k):
        query_vector = self.embeddings.encode(question, convert_to_numpy=True).astype(np.float32).tolist()
        db = DB_Operations(is_age_enabled = True)

        results = db.get_from_db(query_vector, question, candidate_pool_limit=3 * top_k)
        return results