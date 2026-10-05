import os
import uuid
import chromadb
from chromadb.config import Settings
import asyncio
from backend.llm.router import _ollama_client

# Define where to store ChromaDB data locally
MEMORY_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "memory")
os.makedirs(MEMORY_DIR, exist_ok=True)

# Initialize ChromaDB persistent client
chroma_client = chromadb.PersistentClient(
    path=MEMORY_DIR,
    settings=Settings(anonymized_telemetry=False)
)

# Create or get the collection for conversation memory
collection = chroma_client.get_or_create_collection(name="conversation_memory")

async def get_embedding(text: str) -> list[float]:
    """Generate an embedding using Ollama's nomic-embed-text."""
    response = await _ollama_client.embeddings(
        model="nomic-embed-text",
        prompt=text
    )
    return response["embedding"]

async def save_session_memory(session_id: str, context: list[dict]):
    """
    Saves a completed conversation session into ChromaDB.
    Combines consecutive user and assistant messages into single chunks for better semantic retrieval.
    """
    if not context:
        return
        
    chunks = []
    metadata_list = []
    ids = []
    
    current_chunk = ""
    for msg in context:
        role = msg.get("role")
        content = msg.get("content", "").strip()
        
        if not content:
            continue
            
        if role == "system" or role == "tool" or msg.get("is_tool"):
            continue
            
        current_chunk += f"{role.capitalize()}: {content}\n"
        
        # When the assistant responds, we consider that a complete interaction chunk
        if role == "assistant":
            chunks.append(current_chunk.strip())
            metadata_list.append({
                "session_id": session_id,
                "type": "interaction"
            })
            ids.append(f"{session_id}_{uuid.uuid4().hex[:8]}")
            current_chunk = ""
            
    # If there's leftover text (e.g., user ended the conversation without an assistant reply)
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
        metadata_list.append({
            "session_id": session_id,
            "type": "interaction"
        })
        ids.append(f"{session_id}_{uuid.uuid4().hex[:8]}")

    if not chunks:
        return
        
    # Generate embeddings concurrently for all chunks
    try:
        embeddings = await asyncio.gather(*[get_embedding(chunk) for chunk in chunks])
        
        # Add to ChromaDB
        # ChromaDB operations are blocking, so we run in executor if needed, 
        # but the python client is fast enough for small batches
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None, 
            lambda: collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=chunks,
                metadatas=metadata_list
            )
        )
        print(f"Saved {len(chunks)} memory chunks for session {session_id}")
    except Exception as e:
        print(f"Error saving session memory: {e}")

async def search_memory(query: str, limit: int = 5) -> list[str]:
    """
    Searches ChromaDB for past conversation chunks semantically similar to the query.
    """
    try:
        query_embedding = await get_embedding(query)
        
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(
            None,
            lambda: collection.query(
                query_embeddings=[query_embedding],
                n_results=limit
            )
        )
        
        if not results or not results["documents"] or not results["documents"][0]:
            return []
            
        return results["documents"][0]
    except Exception as e:
        print(f"Error searching memory: {e}")
        return []

async def delete_session_memory(session_id: str):
    """
    Deletes all conversation chunks for a given session_id from ChromaDB.
    """
    try:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            lambda: collection.delete(
                where={"session_id": session_id}
            )
        )
        print(f"Deleted memory for session {session_id}")
    except Exception as e:
        print(f"Error deleting session memory: {e}")
