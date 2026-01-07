from __future__ import annotations

import os
from typing import List, Dict, Any, Optional
from pathlib import Path
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import hashlib

# Configuration
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
COLLECTION_NAME = "knowledge_base"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Initialize embedding model
_embedding_model: Optional[SentenceTransformer] = None

def get_embedding_model() -> SentenceTransformer:
    """Lazy load the embedding model."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model

def preload_embedding_model():
    """Pre-load the embedding model at startup for faster first query."""
    get_embedding_model()

# Initialize ChromaDB client
_chroma_client: Optional[chromadb.ClientAPI] = None
_collection: Optional[chromadb.Collection] = None

def get_chroma_client() -> chromadb.ClientAPI:
    """Get or create ChromaDB client."""
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH,
            settings=Settings(anonymized_telemetry=False)
        )
    return _chroma_client

def get_collection() -> chromadb.Collection:
    """Get or create the knowledge base collection."""
    global _collection
    if _collection is None:
        client = get_chroma_client()
        try:
            _collection = client.get_collection(name=COLLECTION_NAME)
        except Exception:
            # Collection doesn't exist, create it
            _collection = client.create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
    return _collection

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into overlapping chunks.
    
    Args:
        text: The text to chunk
        chunk_size: Maximum size of each chunk (in characters)
        chunk_overlap: Number of characters to overlap between chunks
    
    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Try to break at sentence boundaries
        if end < len(text):
            # Look for sentence endings
            last_period = chunk.rfind('.')
            last_newline = chunk.rfind('\n')
            break_point = max(last_period, last_newline)
            
            if break_point > chunk_size * 0.5:  # Only break if we're past halfway
                chunk = chunk[:break_point + 1]
                end = start + break_point + 1
        
        chunks.append(chunk.strip())
        start = end - chunk_overlap
    
    return chunks

def generate_id(text: str, metadata: Dict[str, Any] = None) -> str:
    """Generate a unique ID for a document chunk."""
    content = text + str(metadata or {})
    return hashlib.md5(content.encode()).hexdigest()

def add_documents(documents: List[Dict[str, Any]]) -> int:
    """
    Add documents to the knowledge base.
    
    Args:
        documents: List of dicts with keys:
            - text: The document text
            - title: Document title (optional)
            - source: Source identifier (optional)
            - metadata: Additional metadata (optional)
    
    Returns:
        Number of chunks added
    """
    collection = get_collection()
    model = get_embedding_model()
    
    all_chunks = []
    all_ids = []
    all_metadatas = []
    
    for doc in documents:
        text = doc.get("text", "")
        if not text:
            continue
        
        title = doc.get("title", "Untitled")
        source = doc.get("source", "unknown")
        metadata = doc.get("metadata", {})
        
        # Chunk the document
        chunks = chunk_text(text)
        
        for i, chunk in enumerate(chunks):
            chunk_id = generate_id(chunk, {"title": title, "source": source, "chunk": i})
            all_chunks.append(chunk)
            all_ids.append(chunk_id)
            all_metadatas.append({
                "title": title,
                "source": source,
                "chunk_index": i,
                "total_chunks": len(chunks),
                **metadata
            })
    
    if not all_chunks:
        return 0
    
    # Generate embeddings
    embeddings = model.encode(all_chunks, show_progress_bar=False).tolist()
    
    # Add to ChromaDB
    collection.add(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadatas
    )
    
    return len(all_chunks)

# Simple in-memory cache for KB searches (last 100 queries)
_kb_cache: Dict[str, tuple] = {}
_cache_max_size = 100

def search_kb(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Search the knowledge base using semantic similarity.
    Uses caching to speed up repeated queries.
    
    Args:
        query: The search query
        top_k: Number of results to return
    
    Returns:
        List of dicts with keys: title, snippet, source, score
    """
    # Check cache first
    cache_key = f"{query}:{top_k}"
    if cache_key in _kb_cache:
        return _kb_cache[cache_key]
    
    collection = get_collection()
    model = get_embedding_model()
    
    # Check if collection is empty
    try:
        count = collection.count()
        if count == 0:
            return []
    except Exception:
        return []
    
    # Generate query embedding
    query_embedding = model.encode([query], show_progress_bar=False).tolist()[0]
    
    # Search
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"]
    )
    
    # Format results
    hits = []
    if results["documents"] and len(results["documents"][0]) > 0:
        for i, (doc, metadata, distance) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )):
            # Convert distance to similarity score (cosine distance -> similarity)
            score = 1 - distance
            
            hits.append({
                "title": metadata.get("title", "Untitled"),
                "snippet": doc,
                "source": metadata.get("source", "unknown"),
                "score": score,
                "metadata": metadata
            })
    
    # Cache the result (simple LRU: remove oldest if cache is full)
    if len(_kb_cache) >= _cache_max_size:
        # Remove oldest entry (simple FIFO)
        oldest_key = next(iter(_kb_cache))
        del _kb_cache[oldest_key]
    _kb_cache[cache_key] = hits
    
    return hits

def delete_collection():
    """Delete the entire knowledge base collection."""
    global _collection
    try:
        client = get_chroma_client()
        client.delete_collection(name=COLLECTION_NAME)
        _collection = None
    except Exception:
        pass

def get_collection_stats() -> Dict[str, Any]:
    """Get statistics about the knowledge base."""
    try:
        collection = get_collection()
        count = collection.count()
        return {
            "total_chunks": count,
            "collection_name": COLLECTION_NAME,
            "embedding_model": EMBEDDING_MODEL
        }
    except Exception:
        return {
            "total_chunks": 0,
            "collection_name": COLLECTION_NAME,
            "embedding_model": EMBEDDING_MODEL
        }



