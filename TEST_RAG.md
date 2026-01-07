# Step-by-Step RAG Testing Guide

Follow these steps to test if RAG is working in your chatbot.

## Step 1: Install Dependencies

Make sure all required packages are installed:

```bash
cd /Users/ananya/Desktop/support_bot
pip install -r requirements.txt
```

**Note:** The first time you run this, it will download the embedding model (`all-MiniLM-L6-v2`), which may take a minute or two.

## Step 2: Create a Test Document

Create a simple test document with information that's easy to verify:

```bash
cat > test_document.txt << 'EOF'
Our company offers 24/7 customer support. 
You can reach us at support@example.com or call 1-800-SUPPORT.
Our business hours are Monday through Friday, 9 AM to 5 PM PST.
We offer free shipping on orders over $50.
Our return policy allows returns within 30 days of purchase.
EOF
```

## Step 3: Add the Document to Knowledge Base

Add the test document to your knowledge base:

```bash
python add_documents.py --file test_document.txt --title "Company Support Info" --source "internal"
```

**Expected output:**
```
Adding 1 document(s) to knowledge base...
Successfully added X chunk(s) to the knowledge base.

Knowledge base now contains X total chunks.
```

## Step 4: Verify Document Was Added

Check that the document was successfully added:

```bash
python add_documents.py --stats
```

**Expected output:**
```json
{
  "total_chunks": X,
  "collection_name": "knowledge_base",
  "embedding_model": "all-MiniLM-L6-v2"
}
```

You should see `total_chunks` > 0.

## Step 5: Start the Chatbot Server

Start your FastAPI server:

```bash
uvicorn app:app --reload
```

**Expected output:**
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete.
```

## Step 6: Test via Chat Interface

### Option A: Use the Web Interface

1. Open `chat.html` in your browser
2. Ask a question that should match your test document, for example:
   - "What are your business hours?"
   - "What is your return policy?"
   - "How can I contact support?"
   - "Do you offer free shipping?"

### Option B: Test via API (curl)

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "sessionId": "test-session-123",
    "message": "What are your business hours?"
  }'
```

## Step 7: Verify RAG is Working

Look for these indicators that RAG is working:

### ✅ Success Indicators:

1. **The answer matches your document content:**
   - If you ask "What are your business hours?", it should mention "Monday through Friday, 9 AM to 5 PM PST"

2. **Sources section includes your KB source:**
   - The response should have a "Sources:" section
   - It should list something like: `[1] Company Support Info (internal)`

3. **No web search was triggered:**
   - Check the response - it should NOT include web URLs
   - The answer should come from your knowledge base

4. **Confidence level:**
   - The response should have `"confidence": "medium"` or `"high"` (not "low")
   - The `"mode"` should be `"grounded"` (not "general")

### ❌ If RAG is NOT working:

- The answer doesn't match your document
- Sources section is missing or shows web URLs instead
- The chatbot says it doesn't have that information
- Confidence is "low" and mode is "general"

## Step 8: Test with a Question NOT in Your KB

To verify the system still uses web search when needed:

Ask something that's NOT in your knowledge base:
- "What's the weather today?"
- "Who is the CEO of Tesla?"

**Expected behavior:**
- The planner should decide to use web_search
- The response should include web URLs in Sources
- This confirms both RAG and web search work together

## Step 9: Test Combined RAG + Web Search

Add another document and ask a question that needs both:

```bash
cat > company_info.txt << 'EOF'
Our company was founded in 2020. We specialize in AI chatbots.
EOF

python add_documents.py --file company_info.txt --title "Company History" --source "internal"
```

Then ask: "When was your company founded and what's the current date?"

**Expected behavior:**
- RAG provides the founding year (2020)
- Web search provides the current date
- Both sources are cited

## Troubleshooting

### Issue: "No module named 'chromadb'"
**Solution:** `pip install chromadb sentence-transformers torch`

### Issue: "No module named 'sentence_transformers'"
**Solution:** `pip install sentence-transformers`

### Issue: Document added but no results when querying
**Check:**
1. Verify document was added: `python add_documents.py --stats`
2. Try a more specific query that matches your document text
3. Check server logs for errors

### Issue: Getting web search results instead of KB results
**Possible reasons:**
1. The planner decided web search is needed (for current/real-time info)
2. KB search returned no results (query doesn't match document content)
3. Try asking questions that directly match text in your document

### Issue: Server crashes on startup
**Check:**
1. Make sure Ollama is running (if using local LLM)
2. Check Python version (should be 3.8+)
3. Check server logs for specific error messages

## Quick Test Script

Here's a quick test you can run:

```bash
# 1. Add test document
echo "Our support email is help@example.com. We respond within 24 hours." > test.txt
python add_documents.py --file test.txt --title "Support Contact" --source "test"

# 2. Check stats
python add_documents.py --stats

# 3. Test query (make sure server is running)
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"sessionId": "test", "message": "What is your support email?"}'
```

If RAG is working, you should get a response mentioning "help@example.com" with a source citation.








