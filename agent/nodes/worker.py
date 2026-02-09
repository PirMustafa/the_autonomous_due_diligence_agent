"""
Worker Node — Step 2 of the Due Diligence Agent.

Iterates through research questions, executes web searches,
and stores the results in the agent state.
"""

from agent.state import AgentState, SearchResult
from agent.tools.search import web_search, news_search
from agent.tools.utils import clean_text, truncate


def worker_node(state: AgentState) -> dict:
    """
    Worker node: executes searches for each pending research question.
    
    Reads: research_questions, questions_to_retry
    Writes: search_results, messages
    """
    # Determine which questions to work on
    # Priority: retry questions first, then pending questions
    questions_to_retry = state.get("questions_to_retry", [])
    all_questions = state.get("research_questions", [])

    if questions_to_retry:
        questions = questions_to_retry
        print(f"\n{'='*60}")
        print(f"[WORKER] Retrying {len(questions)} refined questions...")
        print(f"{'='*60}")
    else:
        questions = [q for q in all_questions if q["status"] == "pending"]
        print(f"\n{'='*60}")
        print(f"[WORKER] Researching {len(questions)} questions...")
        print(f"{'='*60}")

    new_results = []
    log_messages = []

    for q in questions:
        query = q["question"]
        category = q["category"]
        question_id = q["id"]

        print(f"\n  [SEARCH] [{category.upper()}] Searching: {query}")

        # Use news_search for risk-related queries, web_search for everything else
        if category == "risks":
            search_data = news_search(query)
        else:
            search_data = web_search(query)

        # Process results
        if search_data.get("error"):
            print(f"     [ERROR] Search error: {search_data['error']}")
            content = ""
            sources = []
        else:
            # Combine all result content
            content_parts = []
            sources = []

            # Include Tavily's AI answer if available
            if search_data.get("answer"):
                content_parts.append(f"Summary: {search_data['answer']}")

            for r in search_data.get("results", []):
                if r["content"]:
                    content_parts.append(
                        f"[{r['title']}]: {clean_text(r['content'])}"
                    )
                if r["url"]:
                    sources.append(r["url"])

            content = "\n\n".join(content_parts)
            content = truncate(content, max_chars=3000)

        if content:
            print(f"     [OK] Found {len(sources)} sources, {len(content)} chars")
        else:
            print(f"     [WARNING] No useful results found")

        new_results.append(SearchResult(
            question_id=question_id,
            query=query,
            content=content,
            sources=sources,
            is_valid=bool(content),
        ))

        log_messages.append(
            f"Worker searched '{query}' → {len(sources)} sources, "
            f"{'valid' if content else 'empty'}"
        )

    return {
        "search_results": new_results,
        "questions_to_retry": [],  # Clear the retry queue
        "messages": log_messages,
    }
