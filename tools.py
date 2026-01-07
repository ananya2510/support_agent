from __future__ import annotations

from typing import List, Dict, Any
from duckduckgo_search import DDGS

import re
import ipaddress
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from readability import Document


# -----------------------------
# Web Search
# -----------------------------
def web_search(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append(
                {
                    "title": r.get("title"),
                    "url": r.get("href"),
                    "snippet": r.get("body"),
                }
            )
    return results


# -----------------------------
# Safety: block SSRF targets
# -----------------------------
PRIVATE_HOSTS = {"localhost", "127.0.0.1", "::1"}

def _host_is_private_or_local(host: str) -> bool:
    host = host.strip().lower()
    if host in PRIVATE_HOSTS:
        return True

    # If it's an IP, block private/reserved ranges
    try:
        ip = ipaddress.ip_address(host)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
        )
    except ValueError:
        # Not an IP; allow domain names
        return False

def is_safe_url(url: str) -> bool:
    try:
        p = urlparse(url.strip())
        if p.scheme not in ("http", "https"):
            return False
        if not p.netloc:
            return False
        host = p.hostname or ""
        if not host:
            return False
        if _host_is_private_or_local(host):
            return False
        return True
    except Exception:
        return False


# -----------------------------
# Fetch + extract readable text
# -----------------------------
FETCH_TIMEOUT = 15.0
MAX_CHARS = 12000  # keep context bounded

async def fetch_url_text(url: str) -> str:
    url = url.strip()
    if not is_safe_url(url):
        raise ValueError(f"Unsafe URL blocked: {url}")

    async with httpx.AsyncClient(timeout=FETCH_TIMEOUT, follow_redirects=True) as client:
        r = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        html = r.text

    # readability -> main content
    doc = Document(html)
    main_html = doc.summary()
    soup = BeautifulSoup(main_html, "html.parser")
    text = soup.get_text(separator="\n", strip=True)

    # Normalize whitespace
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:MAX_CHARS]


# -----------------------------
# Weather (Open-Meteo, no key)
# -----------------------------
async def get_weather(location: str) -> Dict[str, Any]:
    """
    Free weather (no API key) using Open-Meteo:
    1) Geocode location -> lat/lon
    2) Fetch current temperature (C) and local time
    """
    location = location.strip()
    async with httpx.AsyncClient(timeout=20.0) as client:
        # Geocode
        geo = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
        )
        geo.raise_for_status()
        geo_data = geo.json()
        results = geo_data.get("results") or []
        if not results:
            return {"ok": False, "error": f"Could not find location: {location}"}

        r0 = results[0]
        lat, lon = r0["latitude"], r0["longitude"]
        place = ", ".join([p for p in [r0.get("name"), r0.get("admin1"), r0.get("country")] if p])

        # Current weather
        wx = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m",
                "timezone": "auto",
            },
        )
        wx.raise_for_status()
        wx_data = wx.json()

    current = wx_data.get("current") or {}
    temp_c = current.get("temperature_2m")
    time_str = current.get("time")          # e.g. 2025-12-17T15:17
    tz_name = wx_data.get("timezone")       # e.g. America/Los_Angeles

    return {
        "ok": True,
        "place": place,
        "temp_c": temp_c,
        "time": time_str,
        "timezone": tz_name,
        "source": "https://open-meteo.com/",
    }

def c_to_f(c: float) -> float:
    return (c * 9.0 / 5.0) + 32.0


# -----------------------------
# Knowledge Base (RAG)
# -----------------------------
def search_kb(query: str) -> List[Dict]:
    """
    Search the knowledge base using RAG.
    Returns list of dicts with keys: title, snippet, source, score
    """
    try:
        from rag import search_kb as rag_search
        return rag_search(query, top_k=5)
    except ImportError:
        # RAG not available, return empty
        return []
    except Exception:
        # Error in RAG search, return empty
        return []

def create_ticket(summary: str, details: str) -> Dict:
    return {"ticket_id": "TICKET-PLACEHOLDER", "summary": summary, "details": details}