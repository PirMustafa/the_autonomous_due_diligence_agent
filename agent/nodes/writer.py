"""
Writer Node — Step 4 of the Due Diligence Agent.

Synthesizes all verified facts and search results into a structured
Investment Memo in Markdown format with citations.
"""

import os
from datetime import datetime
from langchain_ollama import ChatOllama
from agent.state import AgentState
from agent.tools.utils import format_sources
from prompts.writer_prompt import WRITER_SYSTEM_PROMPT, WRITER_USER_PROMPT
from config import WRITER_MODEL, OLLAMA_BASE_URL, OUTPUT_DIR


def writer_node(state: AgentState) -> dict:
    """
    Writer node: generates the final investment memo.
    
    Reads: company, company_url, investment_context, verified_facts, search_results
    Writes: report, current_phase, messages
    """
    company = state["company"]
    company_url = state.get("company_url", "")
    investment_context = state.get("investment_context", "")
    verified_facts = state.get("verified_facts", [])
    search_results = state.get("search_results", [])

    print(f"\n{'='*60}")
    print(f"[WRITER] Generating Investment Memo for {company}...")
    print(f"{'='*60}")

    # Format verified facts for the prompt
    facts_text = _format_verified_facts(verified_facts)
    results_text = _format_search_results(search_results)

    user_msg = WRITER_USER_PROMPT.format(
        company=company,
        company_url=company_url,
        investment_context=investment_context,
        verified_facts=facts_text,
        search_results=results_text,
    )

    # Call Ollama with higher token limit for long output
    llm = ChatOllama(
        model=WRITER_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.4,
        num_predict=4096,  # Allow longer output for the full memo
    )

    response = llm.invoke([
        {"role": "system", "content": WRITER_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ])

    report = response.content.strip()

    # Save the report to a file
    filename = _save_report(company, report)
    print(f"\n  [SAVED] Report saved to: {filename}")

    return {
        "report": report,
        "current_phase": "done",
        "messages": [f"Writer generated investment memo for {company} → {filename}"],
    }


def _format_verified_facts(facts: list) -> str:
    """Format verified facts for the writer prompt."""
    if not facts:
        return "No verified facts available."

    sections = {}
    for fact in facts:
        cat = fact.get("category", "general")
        if cat not in sections:
            sections[cat] = []

        confidence_badge = {
            "high": "[HIGH]",
            "medium": "[MEDIUM]",
            "low": "[LOW]",
        }.get(fact.get("confidence", "medium"), "[MEDIUM]")

        entry = (
            f"[{confidence_badge}] {fact['claim']}\n"
            f"Sources: {', '.join(fact.get('sources', [])[:3])}"
        )
        sections[cat].append(entry)

    output = []
    for category, entries in sections.items():
        output.append(f"\n### {category.upper().replace('_', ' ')}")
        for entry in entries:
            output.append(entry)

    return "\n\n".join(output)


def _format_search_results(results: list) -> str:
    """Format raw search results for the writer prompt."""
    if not results:
        return "No search results available."

    output = []
    for sr in results:
        if sr.get("content"):
            output.append(
                f"Query: {sr['query']}\n"
                f"Content: {sr['content'][:800]}\n"
                f"Sources: {', '.join(sr.get('sources', [])[:3])}"
            )

    return "\n\n---\n\n".join(output) if output else "No useful results."


def _save_report(company: str, report: str) -> str:
    """Save the report as a markdown file in the output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = company.lower().replace(" ", "_").replace("/", "_")
    filename = f"{safe_name}_due_diligence_{timestamp}.md"
    filepath = os.path.join(OUTPUT_DIR, filename)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(report)

    return filepath
