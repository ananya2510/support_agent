# RAG (Retrieval-Augmented Generation) Implementation

This chatbot now includes RAG functionality to answer questions using your own knowledge base.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **The RAG system will automatically initialize** when you first use it. It uses:
   - **ChromaDB** for vector storage (persistent, stored in `./chroma_db/`)
   - **sentence-transformers** for embeddings (model: `all-MiniLM-L6-v2` by default)

## Adding Documents to Knowledge Base

### Option 1: Single Text File
```bash
python add_documents.py --file document.txt --title "My Document" --source "internal"
```

### Option 2: Directory of Text Files
```bash
python add_documents.py --dir ./documents --source "docs"
```

### Option 3: Direct Text Input
```bash
python add_documents.py --text "Your text content here" --title "Quick Add" --source "manual"
```

### Option 4: JSON File
Create a JSON file with documents:
```json
[
  {
    "text": "Document content here...",
    "title": "Document Title",
    "source": "internal",
    "metadata": {}
  }
]
```
Then:
```bash
python add_documents.py --json documents.json
```

## Viewing Knowledge Base Stats

```bash
python add_documents.py --stats
```

## How It Works

1. **Document Ingestion:**
   - Documents are automatically chunked into ~500 character segments with 50 character overlap
   - Each chunk is embedded using sentence-transformers
   - Chunks are stored in ChromaDB with metadata (title, source, etc.)

2. **Query Processing:**
   - When a user asks a question, the query is embedded
   - Semantic search finds the most relevant chunks from the knowledge base
   - Top 5 most relevant chunks are retrieved and passed to the LLM

3. **Response Generation:**
   - The LLM uses both knowledge base chunks and web search results (if any) to generate answers
   - Sources are cited in the response

## Configuration

You can customize the RAG system via environment variables:

- `EMBEDDING_MODEL`: Embedding model to use (default: `all-MiniLM-L6-v2`)
- `CHROMA_DB_PATH`: Path to store ChromaDB (default: `./chroma_db`)

## Example Usage

1. Add some documents:
   ```bash
   echo "Our company offers 24/7 support. Contact us at support@example.com" > support_info.txt
   python add_documents.py --file support_info.txt --title "Support Info" --source "internal"
   ```

2. Ask the chatbot:
   - "What are your support hours?"
   - The chatbot will search the knowledge base and answer using your documents!

## Notes

- The knowledge base is persistent - documents remain after server restarts
- Documents are chunked automatically for better retrieval
- The system combines RAG with web search when needed
- Wikipedia sources are automatically excluded from web search








