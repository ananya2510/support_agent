#!/usr/bin/env python3
"""
Utility script to add documents to the knowledge base.

Usage:
    python add_documents.py --file document.txt --title "My Document" --source "internal"
    python add_documents.py --dir ./documents --source "docs"
    python add_documents.py --text "Some text content" --title "Quick Add"
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any
from rag import add_documents, get_collection_stats

def read_text_file(file_path: Path) -> str:
    """Read text from a file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

def read_documents_from_dir(directory: Path, source: str = "files") -> List[Dict[str, Any]]:
    """Read all text files from a directory."""
    documents = []
    for file_path in directory.rglob("*.txt"):
        try:
            text = read_text_file(file_path)
            documents.append({
                "text": text,
                "title": file_path.stem,
                "source": source,
                "metadata": {"file_path": str(file_path)}
            })
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
    return documents

def main():
    parser = argparse.ArgumentParser(description="Add documents to the knowledge base")
    parser.add_argument("--file", type=str, help="Path to a text file to add")
    parser.add_argument("--dir", type=str, help="Path to a directory containing text files")
    parser.add_argument("--text", type=str, help="Text content to add directly")
    parser.add_argument("--title", type=str, default="Untitled", help="Title for the document")
    parser.add_argument("--source", type=str, default="manual", help="Source identifier")
    parser.add_argument("--json", type=str, help="Path to JSON file with documents array")
    parser.add_argument("--stats", action="store_true", help="Show knowledge base statistics")
    
    args = parser.parse_args()
    
    if args.stats:
        stats = get_collection_stats()
        print(json.dumps(stats, indent=2))
        return
    
    documents = []
    
    if args.json:
        # Load from JSON file
        with open(args.json, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                documents = data
            elif isinstance(data, dict) and "documents" in data:
                documents = data["documents"]
    elif args.file:
        # Single file
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"Error: File not found: {file_path}")
            return
        text = read_text_file(file_path)
        documents.append({
            "text": text,
            "title": args.title if args.title != "Untitled" else file_path.stem,
            "source": args.source
        })
    elif args.dir:
        # Directory
        dir_path = Path(args.dir)
        if not dir_path.exists() or not dir_path.is_dir():
            print(f"Error: Directory not found: {dir_path}")
            return
        documents = read_documents_from_dir(dir_path, args.source)
    elif args.text:
        # Direct text
        documents.append({
            "text": args.text,
            "title": args.title,
            "source": args.source
        })
    else:
        parser.print_help()
        return
    
    if not documents:
        print("No documents to add.")
        return
    
    print(f"Adding {len(documents)} document(s) to knowledge base...")
    chunks_added = add_documents(documents)
    print(f"Successfully added {chunks_added} chunk(s) to the knowledge base.")
    
    # Show stats
    stats = get_collection_stats()
    print(f"\nKnowledge base now contains {stats['total_chunks']} total chunks.")

if __name__ == "__main__":
    main()








