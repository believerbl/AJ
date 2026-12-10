import hashlib
import logging
import warnings
from typing import Dict, Optional

# Suppress ChromaDB internal offline deserialization warnings
warnings.filterwarnings("ignore", category=UserWarning, module="chromadb")

import chromadb
from chromadb.utils import embedding_functions

import config

logger = logging.getLogger(__name__)

# Share a single CPU embedding model across all scoped RAGMemory namespaces
_SHARED_EMBEDDING_FN = None
_SHARED_CLIENT = None


def _get_shared_client():
    global _SHARED_CLIENT
    if _SHARED_CLIENT is None:
        _SHARED_CLIENT = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
    return _SHARED_CLIENT


def _get_shared_embedding_fn():
    global _SHARED_EMBEDDING_FN
    if _SHARED_EMBEDDING_FN is None:
        _SHARED_EMBEDDING_FN = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.EMBEDDING_MODEL_NAME
        )
    return _SHARED_EMBEDDING_FN


class RAGMemory:
    """
    Namespace-scoped persistent long-term memory for Augmented Jackdaw.

    Uses ChromaDB as the vector store and all-MiniLM-L6-v2 (CPU-friendly,
    ~80 MB) as the shared embedding model. Each profile/host app can isolate
    its memories in its own ChromaDB collection (e.g. "aj_memory" vs
    "storage_memory") without loading duplicate embedding weights in RAM.
    """

    def __init__(self, collection_name: str = config.DEFAULT_MEMORY_NAMESPACE):
        self.collection_name = collection_name
        self.collection = None
        self._init_db()

    def _init_db(self):
        try:
            client = _get_shared_client()
            embedding_fn = _get_shared_embedding_fn()

            self.collection = client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                f"RAGMemory[{self.collection_name}] ready — {self.collection.count()} memories "
                f"loaded from {config.CHROMA_DB_DIR}"
            )
        except Exception as e:
            logger.error(f"RAGMemory[{self.collection_name}] failed to initialise: {e}")
            self.collection = None

    def add_memory(self, text: str, metadata: Optional[dict] = None) -> str:
        """
        Store a fact or observation with content-addressed MD5 deduplication.
        """
        if self.collection is None:
            return "Error: memory store is not available."

        if not text.strip():
            return "Error: cannot save an empty memory."

        doc_id = hashlib.md5(text.encode("utf-8")).hexdigest()
        meta = {"source": "aj_explicit", "namespace": self.collection_name}
        if metadata:
            meta.update(metadata)

        try:
            self.collection.upsert(
                documents=[text],
                metadatas=[meta],
                ids=[doc_id],
            )
            logger.info(f"[RAGMemory:{self.collection_name}] saved: {text[:80]}")
            return f"Memory saved: \"{text[:80]}\""
        except Exception as e:
            logger.error(f"[RAGMemory:{self.collection_name}] add_memory failed: {e}")
            return f"Error saving memory: {e}"

    def query_memory(self, query: str, k: int = 3) -> Optional[str]:
        """
        Retrieve the k most semantically relevant memories for a query.
        """
        if self.collection is None:
            return None

        count = self.collection.count()
        if count == 0:
            return None

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=min(k, count),
            )

            docs = results.get("documents", [[]])[0]
            if not docs:
                return None

            lines = [f"[Memory ({self.collection_name}) - relevant facts from past sessions]"]
            for i, doc in enumerate(docs, 1):
                lines.append(f"{i}. {doc}")

            return "\n".join(lines)
        except Exception as e:
            logger.error(f"[RAGMemory:{self.collection_name}] query_memory failed: {e}")
            return None

    def memory_count(self) -> int:
        return self.collection.count() if self.collection else 0


class ScopedMemoryManager:
    """Caches RAGMemory instances per namespace so profiles stay isolated."""

    def __init__(self) -> None:
        self._stores: Dict[str, RAGMemory] = {}

    def get(self, namespace: str = config.DEFAULT_MEMORY_NAMESPACE) -> RAGMemory:
        if namespace not in self._stores:
            self._stores[namespace] = RAGMemory(collection_name=namespace)
        return self._stores[namespace]
