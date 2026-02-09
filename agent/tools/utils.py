"""
Utility functions for text processing, cleaning, and validation.
"""

import re


def is_empty_or_useless(text: str) -> bool:
    """
    Check if a search result is empty or contains signals that indicate
    no useful data was found. Used by the Critic for query refinement.
    """
    if not text or len(text.strip()) < 50:
        return True

    useless_signals = [
        "no results found",
        "404 not found",
        "page not found",
        "access denied",
        "could not find",
        "we couldn't find",
        "did not match any",
        "no information available",
        "sorry, we couldn't",
    ]
    text_lower = text.lower()
    return any(signal in text_lower for signal in useless_signals)


def extract_numbers(text: str) -> list[str]:
    """
    Extract monetary/numeric values from text for fact-checking.
    Matches patterns like $10B, $1.5 billion, 65%, 10,000, etc.
    """
    patterns = [
        r'\$[\d,.]+\s*(?:billion|million|trillion|[BMT])\b',
        r'\$[\d,.]+',
        r'[\d,.]+\s*(?:billion|million|trillion)',
        r'[\d,.]+%',
    ]
    combined = "|".join(patterns)
    matches = re.findall(combined, text, re.IGNORECASE)
    return matches


def clean_text(text: str) -> str:
    """Remove excessive whitespace and normalize text."""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def truncate(text: str, max_chars: int = 3000) -> str:
    """Truncate text to fit in LLM context, preserving complete sentences."""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_period = truncated.rfind('.')
    if last_period > max_chars * 0.7:
        return truncated[:last_period + 1]
    return truncated + "..."


def format_sources(urls: list[str]) -> str:
    """Format a list of URLs as numbered markdown references."""
    if not urls:
        return ""
    lines = []
    for i, url in enumerate(urls, 1):
        lines.append(f"[{i}] {url}")
    return "\n".join(lines)
