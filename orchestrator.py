from __future__ import annotations

import os
import json
import re
import asyncio
from datetime import datetime, date
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

from zoneinfo import ZoneInfo

from db import add_message, get_recent_messages
from guardrails import redact_secrets, classify_answer_mode, enforce_no_hallucinated_policy
from llm_gemini import call_llm, LLMError
from tools import (
    web_search,
    fetch_url_text,
    search_kb,
    create_ticket,
    get_weather,
    c_to_f,
)

load_dotenv()
HISTORY_LIMIT = int(os.getenv("HISTORY_LIMIT", "12"))

SYSTEM_PROMPT = """You are a helpful FAQ/support assistant on a website. Your name is Toby.

Rules:
- Be concise and friendly.
- CRITICAL: If knowledge base snippets or web sources are provided, you MUST use ONLY the information from those sources. Do NOT use general knowledge when sources are provided.
- If NO sources are provided (no knowledge base snippets and no web pages), you can use your general knowledge to answer general knowledge questions.
- Do not invent company-specific policies/pricing/refunds/SLAs/plans. If not provided in the knowledge base or web sources, say you don't have that info.
- Never request passwords, SSNs, or API keys.
- If knowledge base or web sources are provided, you MUST cite them as [1], [2], etc.
- Format responses as: <answer>\n\nSources:\n[1] <source>
- Always capitalize the first letter of the first word in sentences.
- Always use "Sources:" (capitalized).
"""

# Fast heuristic-based web search decision (replaces slow LLM planner call)
def _needs_web_search(user_message: str, kb_hits: List[Dict]) -> bool:
    """
    Fast heuristic to determine if web search is needed.
    Returns True if web search should be used, False otherwise.
    """
    lower = user_message.lower()
    
    # Keywords that indicate need for real-time/current information
    time_sensitive_keywords = [
        "current date", "today's date", "today is", "what day is it",
        "current time", "what time is it", "now", "latest", "recent",
        "current events", "news", "breaking", "update", "updated",
        "version", "release", "announced", "happened", "happening"
    ]
    
    # Check for time-sensitive keywords
    for keyword in time_sensitive_keywords:
        if keyword in lower:
            return True
    
    # If no KB hits, check for factual questions that might need current/accurate info
    if not kb_hits:
        # Questions about people, companies, current facts - use web search for accuracy
        if any(phrase in lower for phrase in [
            "who is", "who was", "ceo of", "founder of", "president of",
            "current", "latest", "recent", "now", "today"
        ]):
            return True
        
        # Questions starting with what/when/where/who/how/why
        if any(word in lower for word in ["what", "when", "where", "who", "how", "why"]):
            # For "who is" type questions, prefer web search for current info
            if "who is" in lower or "who was" in lower:
                return True
            # For other question words, only use web search if it seems like it needs current info
            if any(word in lower for word in ["current", "latest", "recent", "now"]):
                return True
    
    return False

FINAL_PROMPT = """Format all responses exactly like this:

<your answer, 1-6 sentences max>

Sources:
[1] <source identifier or url>
[2] <source identifier or url>

If no sources are provided (neither knowledge base nor web pages), omit the Sources section entirely and answer using your general knowledge if it's a general knowledge question.

CRITICAL REQUIREMENTS:
- Always capitalize the first letter of the first word in your answer.
- If knowledge base snippets are provided, you MUST use ONLY the information from those snippets to answer. DO NOT use general knowledge when sources are provided.
- If the knowledge base contains the answer, extract the EXACT information from it. For example, if the KB says "business hours are Monday through Friday, 9 AM to 5 PM PST", your answer MUST include "Monday through Friday, 9 AM to 5 PM PST" - do NOT say "24/7" or anything else.
- If web pages are provided, use ONLY the information from those pages. Extract relevant information from the web page content.
- For weather queries: If web pages are provided, they contain weather information. Extract temperature, conditions, and location. DO NOT say you couldn't find the information - it IS in the web sources.
- If NO sources are provided (no KB snippets and no web pages), you can answer general knowledge questions using your knowledge. For example, questions like "who is the CEO of Tesla" or "what is the capital of France" can be answered from general knowledge.
- NEVER say "I don't have information" or "I couldn't find that information" if you can answer the question from general knowledge and no sources were provided.
- NEVER say "I don't have information" if the knowledge base or web pages contain the answer. If web pages are provided, they contain relevant information - extract and use it.
- For knowledge base sources, use the SOURCE field (e.g., "internal", "docs", etc.) in the Sources section as "[1] internal" or "[1] Company Support Info (internal)".
- For web pages, use the URL in the Sources section.
- For weather queries, provide the current temperature, conditions, and forecast if available.
- If you truly cannot find the answer in the provided sources AND it's not a general knowledge question, say "I couldn't find that information in the provided sources."
- Do not add extra sections besides the answer and Sources.
- Always use "Sources:" (capitalized, with capital S).
- Do not include "Answer:" prefix - just provide the answer directly.
"""

def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    block = m.group(0)
    try:
        obj = json.loads(block)
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None

def _format_kb_context(kb_hits: List[Dict]) -> str:
    if not kb_hits:
        return ""
    # More concise format to reduce token usage
    lines = ["KB snippets (use ONLY this info):"]
    for i, h in enumerate(kb_hits, 1):
        title = h.get("title", "Untitled")
        snippet = h.get("snippet", "")
        source = h.get("source", "internal")
        # Truncate long snippets to reduce context
        if len(snippet) > 800:
            snippet = snippet[:800] + "..."
        lines.append(f"[{i}] {title} ({source}): {snippet}")
    return "\n".join(lines).strip()

def _format_web_bundle(pages: List[Dict[str, str]]) -> str:
    lines = ["Web sources (use these):"]
    for i, p in enumerate(pages, 1):
        content = p['content']
        # Truncate long content to reduce context
        if len(content) > 2000:
            content = content[:2000] + "..."
        lines.append(f"[{i}] {p['title']} ({p['url']}): {content}")
    return "\n".join(lines).strip()

def _extract_location_from_weather_question(user_text: str) -> str:
    """
    Very small heuristic:
    - if contains ' in ' -> use everything after it
    - else try stripping 'weather' and punctuation
    """
    t = user_text.strip()
    lower = t.lower()

    if " in " in lower:
        # preserve original casing after split
        parts = re.split(r"\bin\b", t, maxsplit=1, flags=re.IGNORECASE)
        loc = parts[1].strip(" ?.,")
        return loc if loc else t

    # fallback
    loc = re.sub(r"(?i)\b(weather|forecast|can you tell me)\b", "", t).strip(" ?.,")
    return loc if loc else t

def _is_wikipedia_url(url: str) -> bool:
    """Check if a URL is from Wikipedia."""
    if not url:
        return False
    url_lower = url.lower()
    return "wikipedia.org" in url_lower or "wikipedia.org/wiki" in url_lower

def _format_local_time_label(iso_local: str, tz_name: Optional[str]) -> str:
    """
    iso_local: "YYYY-MM-DDTHH:MM" (no offset)
    tz_name: "America/Los_Angeles"
    Output: "3:17pm today" OR "3:17pm on Dec 17"
    """
    # Parse naive local time first
    dt = datetime.fromisoformat(iso_local)

    # Attach timezone if available (for "today" comparison)
    if tz_name:
        try:
            tz = ZoneInfo(tz_name)
            dt = dt.replace(tzinfo=tz)
            now = datetime.now(tz)
        except Exception:
            now = datetime.now()
    else:
        now = datetime.now()

    # format "3:17pm"
    time_label = dt.strftime("%-I:%M%p").lower()  # e.g. 3:17pm (macOS supports %-I)
    if dt.date() == now.date():
        return f"{time_label} today"
    else:
        return f"{time_label} on {dt.strftime('%b %-d')}"

async def chat(session_id: str, user_message: str) -> Dict[str, Any]:
    clean_user_message = redact_secrets(user_message)
    add_message(session_id, "user", clean_user_message)

    lower = clean_user_message.lower()
    tool_call = {"tool": "none", "args": {}}

    # -----------------------------
    # Weather fast-path (exact format)
    # -----------------------------
    if "weather" in lower or "forecast" in lower:
        loc = _extract_location_from_weather_question(clean_user_message)
        try:
            wx = await get_weather(loc)
            if wx.get("ok") and wx.get("temp_c") is not None and wx.get("time"):
                c = float(wx["temp_c"])
                f = c_to_f(c)
                when = _format_local_time_label(wx["time"], wx.get("timezone"))

                reply = (
                    f'The weather in {wx["place"]} is {f:.1f}°F, or {c:.1f}°C at {when}.\n\n'
                    f'Sources:\n[1] {wx["source"]}'
                )
                add_message(session_id, "assistant", reply)
                return {
                    "reply": reply,
                    "actions": [{"tool": "weather"}],
                    "confidence": "high",
                    "needsFollowUp": False,
                    "mode": "general",
                }
        except Exception as e:
            # Weather API failed, fall through to web search
            pass

        # Fallback to web search if weather API fails
        # Force web search for weather query
        tool_call = {
            "tool": "web_search",
            "args": {"query": f"current weather {loc}", "max_results": 5}
        }

    # -----------------------------
    # Normal flow (KB + web tool loop)
    # -----------------------------
    history = get_recent_messages(session_id, limit=HISTORY_LIMIT)
    kb_hits = search_kb(clean_user_message)
    mode = classify_answer_mode(len(kb_hits))
    kb_context = _format_kb_context(kb_hits)

    # Step 1: Fast heuristic-based tool decision (replaces slow LLM planner call)
    if "weather" not in lower and "forecast" not in lower:
        if _needs_web_search(clean_user_message, kb_hits):
            tool_call = {
                "tool": "web_search",
                "args": {"query": clean_user_message, "max_results": 5}
            }
        else:
            tool_call = {"tool": "none", "args": {}}

    # Step 2: execute tools
    web_pages: List[Dict[str, str]] = []
    source_urls: List[str] = []
    kb_sources: List[str] = []
    
    # Collect KB sources for citation
    for h in kb_hits:
        source = h.get("source", "internal")
        title = h.get("title", "Untitled")
        if source not in kb_sources:
            kb_sources.append(f"{title} ({source})")

    if tool_call.get("tool") == "web_search":
        args = tool_call.get("args") or {}
        query = args.get("query") or clean_user_message
        max_results = int(args.get("max_results") or 5)

        hits = web_search(query, max_results=max_results)
        # Filter out Wikipedia sources
        hits = [h for h in hits if not _is_wikipedia_url(h.get("url", ""))]
        top_hits = hits[:3]  # limit fetches

        # Parallelize URL fetching for faster performance
        async def fetch_url_safe(hit: Dict[str, Any]) -> Optional[Dict[str, str]]:
            url = hit.get("url") or ""
            title = hit.get("title") or "Untitled"
            snippet = hit.get("snippet") or ""
            if not url or _is_wikipedia_url(url):
                return None
            try:
                content = await fetch_url_text(url)
                if content:
                    return {"title": title, "url": url, "content": content}
            except Exception:
                # If URL fetch fails, use the search snippet as fallback
                if snippet:
                    return {"title": title, "url": url, "content": snippet}
            return None

        # Fetch all URLs in parallel
        fetch_tasks = [fetch_url_safe(h) for h in top_hits]
        results = await asyncio.gather(*fetch_tasks, return_exceptions=True)
        
        for result in results:
            if isinstance(result, dict) and result:
                web_pages.append(result)
                source_urls.append(result["url"])
        
        # Fallback: if no pages were fetched but we have search results with snippets, use them
        if not web_pages and top_hits:
            for hit in top_hits:
                snippet = hit.get("snippet") or ""
                url = hit.get("url") or ""
                title = hit.get("title") or "Untitled"
                if snippet and url:
                    web_pages.append({"title": title, "url": url, "content": snippet})
                    source_urls.append(url)
                    if len(web_pages) >= 3:  # Limit to 3
                        break

    web_bundle = _format_web_bundle(web_pages) if web_pages else ""

    # Step 3: final answer grounded in sources
    final_messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": FINAL_PROMPT},
    ]

    if kb_context:
        final_messages.append({"role": "system", "content": kb_context})
        # Add KB sources info for citation (more concise)
        if kb_sources:
            kb_sources_text = "Cite as: " + ", ".join([f"[{i+1}] {src}" for i, src in enumerate(kb_sources)])
            final_messages.append({"role": "system", "content": kb_sources_text})
    if web_bundle:
        final_messages.append({"role": "system", "content": web_bundle})
        # Special instruction for weather queries with web sources
        if ("weather" in lower or "forecast" in lower) and web_pages:
            final_messages.append({
                "role": "system", 
                "content": "CRITICAL: This is a weather query. The web sources contain weather information. You MUST extract and provide the current temperature, weather conditions (sunny, cloudy, rainy, etc.), and location from the web sources. DO NOT say 'I couldn't find that information' - the weather information IS in the provided web sources. Look for temperature (in Fahrenheit or Celsius), conditions, and location name."
            })

    final_messages.extend(history)
    
    # Ensure the current user message is included if not already in history
    if not history or history[-1].get("role") != "user":
        final_messages.append({"role": "user", "content": clean_user_message})

    try:
        reply = call_llm(final_messages).strip()
        if not reply:
            reply = "I'm having trouble generating a response right now. Can you rephrase your question?"
            confidence = "low"
        else:
            reply, confidence = enforce_no_hallucinated_policy(reply, mode)
            # Ensure format matches: remove "Answer:" prefix if present, ensure "Sources:" is capitalized
            reply = re.sub(r'^Answer:\s*', '', reply, flags=re.IGNORECASE)
            reply = re.sub(r'^sources:', 'Sources:', reply, flags=re.MULTILINE)
            # Capitalize first letter of the answer if it's lowercase
            # Find the first alphabetic character and capitalize it
            for i, char in enumerate(reply):
                if char.isalpha():
                    reply = reply[:i] + char.upper() + reply[i+1:]
                    break
    except LLMError as e:
        reply = (
            "I couldn't reach the Gemini API. Please check your API key and connection.\n"
            f"Error: {e}"
        )
        confidence = "low"

    add_message(session_id, "assistant", reply)

    return {
        "reply": reply,
        "actions": [{"tool": tool_call.get("tool")}],
        "confidence": confidence,
        "needsFollowUp": ("?" in reply and len(reply) < 600),
        "mode": mode,
    }

async def escalate(session_id: str, summary: str, details: str) -> Dict[str, Any]:
    ticket = create_ticket(summary=summary, details=details)
    add_message(session_id, "assistant", f"Created ticket: {ticket}")
    return ticket
