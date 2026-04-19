"""
Vector Database Memory Service — ChromaDB
==========================================
Provides persistent long-term conversational memory for the AI Agent.
Each user/agent exchange is embedded and stored locally on-disk.
Before every new prompt, the agent recalls the most relevant past interactions
to maintain coherent context across API hits.
"""

import os
from loguru import logger

_client = None
_collection = None

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")


def _get_collection():
    """Lazily initializes the ChromaDB client and collection."""
    global _client, _collection
    if _collection is not None:
        return _collection

    try:
        import chromadb
        from chromadb.config import Settings

        abs_path = os.path.abspath(CHROMA_DIR)
        os.makedirs(abs_path, exist_ok=True)

        _client = chromadb.PersistentClient(path=abs_path)
        _collection = _client.get_or_create_collection(
            name="agent_memory",
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"ChromaDB memory initialized at {abs_path} with {_collection.count()} existing memories.")
        return _collection
    except ImportError:
        logger.warning("chromadb is not installed. Long-term memory disabled.")
        return None
    except Exception as e:
        logger.error(f"Failed to initialize ChromaDB: {e}")
        return None


def store_memory(user_input: str, agent_response: str) -> bool:
    """Embeds and persists a single conversation turn into the vector store."""
    collection = _get_collection()
    if collection is None:
        return False

    import uuid
    from datetime import datetime

    doc_id = uuid.uuid4().hex
    combined_text = f"User: {user_input}\nAgent: {agent_response}"

    try:
        collection.add(
            documents=[combined_text],
            metadatas=[{
                "user_input": user_input[:500],
                "agent_response": agent_response[:500],
                "timestamp": datetime.now().isoformat()
            }],
            ids=[doc_id]
        )
        logger.info(f"Stored memory [{doc_id[:8]}...] — total memories: {collection.count()}")
        return True
    except Exception as e:
        logger.error(f"Failed to store memory: {e}")
        return False


def recall_memory(query: str, top_k: int = 5) -> str:
    """Retrieves the most relevant past interactions for the given query."""
    collection = _get_collection()
    if collection is None or collection.count() == 0:
        return ""

    try:
        results = collection.query(
            query_texts=[query],
            n_results=min(top_k, collection.count())
        )

        if not results or not results["documents"] or not results["documents"][0]:
            return ""

        memories = results["documents"][0]
        formatted = []
        for i, mem in enumerate(memories, 1):
            formatted.append(f"[Memory {i}]: {mem}")

        context = "\n".join(formatted)
        logger.debug(f"Recalled {len(memories)} relevant memories for query.")
        return context
    except Exception as e:
        logger.error(f"Failed to recall memory: {e}")
        return ""


def clear_memory() -> bool:
    """Wipes all stored memories. Use with caution."""
    global _collection
    collection = _get_collection()
    if collection is None:
        return False

    try:
        _client.delete_collection("agent_memory")
        _collection = None
        logger.warning("All agent memories have been cleared.")
        return True
    except Exception as e:
        logger.error(f"Failed to clear memory: {e}")
        return False
