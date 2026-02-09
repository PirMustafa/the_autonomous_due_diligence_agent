"""
AgentState — the shared state schema for the LangGraph due diligence agent.

All nodes read from and write to this typed dictionary as it flows through the graph.
"""

from __future__ import annotations
from typing import TypedDict, Annotated
import operator


class ResearchQuestion(TypedDict):
    """A single research question produced by the Planner."""
    id: int
    category: str        # e.g. "core_business", "tam", "competitors", "financials", "risks"
    question: str        # The actual search question
    status: str          # "pending", "answered", "needs_refinement", "verified"
    retry_count: int     # How many times the worker has retried this question


class SearchResult(TypedDict):
    """A single search result returned by the worker."""
    question_id: int
    query: str           # The actual query sent to the search engine
    content: str         # The text content retrieved
    sources: list[str]   # URLs of sources
    is_valid: bool       # Whether the critic deemed this result useful


class VerifiedFact(TypedDict):
    """A fact that has been cross-verified by the critic."""
    category: str
    claim: str
    evidence: str
    sources: list[str]
    confidence: str      # "high", "medium", "low"


def _merge_lists(a: list, b: list) -> list:
    """Reducer that merges two lists (used by LangGraph's state annotation)."""
    return a + b


class AgentState(TypedDict):
    """
    The central state object passed between all nodes in the graph.
    
    LangGraph uses 'Annotated' with reducer functions so that 
    each node can *append* to list fields instead of overwriting them.
    """
    # ─── Input ─────────────────────────────────────────────
    company: str                    # Company name (e.g. "Stripe")
    company_url: str                # Company website (e.g. "stripe.com")
    investment_context: str         # e.g. "Series E investment"

    # ─── Planner Output ───────────────────────────────────
    research_questions: Annotated[list[ResearchQuestion], _merge_lists]

    # ─── Worker Output ────────────────────────────────────
    search_results: Annotated[list[SearchResult], _merge_lists]

    # ─── Critic Output ────────────────────────────────────
    verified_facts: Annotated[list[VerifiedFact], _merge_lists]
    questions_to_retry: Annotated[list[ResearchQuestion], _merge_lists]

    # ─── Writer Output ────────────────────────────────────
    report: str                     # The final investment memo (markdown)

    # ─── Control Flow ─────────────────────────────────────
    current_phase: str              # "planning", "researching", "reviewing", "writing", "done"
    iteration: int                  # Current loop iteration for the worker→critic cycle
    max_iterations: int             # Safety cap to prevent infinite loops
    messages: Annotated[list[str], _merge_lists]  # Log messages for debugging / UI
