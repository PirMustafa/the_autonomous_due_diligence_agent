"""
Planner Node — Step 1 of the Due Diligence Agent.

Takes the user's high-level request and decomposes it into 5 specific,
searchable research questions covering all critical investment areas.
"""

import json
from langchain_ollama import ChatOllama
from agent.state import AgentState, ResearchQuestion
from prompts.planner_prompt import PLANNER_SYSTEM_PROMPT, PLANNER_USER_PROMPT
from config import PLANNER_MODEL, OLLAMA_BASE_URL


def planner_node(state: AgentState) -> dict:
    """
    Planner node: generates research questions from the user's input.
    
    Reads: company, company_url, investment_context
    Writes: research_questions, current_phase, messages
    """
    company = state["company"]
    company_url = state.get("company_url", "")
    investment_context = state.get("investment_context", "")

    print(f"\n{'='*60}")
    print(f"[PLANNER] Creating research plan for {company}...")
    print(f"{'='*60}")

    # Build the prompt
    user_msg = PLANNER_USER_PROMPT.format(
        company=company,
        company_url=company_url,
        investment_context=investment_context,
    )

    # Call Ollama
    llm = ChatOllama(
        model=PLANNER_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.3,  # Low temp for structured output
    )

    response = llm.invoke([
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ])

    # Parse the JSON response
    questions = _parse_questions(response.content, company)

    # Print the plan
    for q in questions:
        print(f"  [{q['category'].upper()}] {q['question']}")

    return {
        "research_questions": questions,
        "current_phase": "researching",
        "messages": [f"Planner created {len(questions)} research questions for {company}"],
    }


def _parse_questions(response_text: str, company: str) -> list[ResearchQuestion]:
    """
    Parse the LLM's JSON response into ResearchQuestion objects.
    Falls back to default questions if parsing fails.
    """
    try:
        # Try to extract JSON from the response
        text = response_text.strip()
        
        # Find JSON array in the response
        start = text.find('[')
        end = text.rfind(']') + 1
        if start != -1 and end > start:
            json_str = text[start:end]
            raw_questions = json.loads(json_str)
        else:
            raise ValueError("No JSON array found in response")

        questions = []
        for q in raw_questions:
            questions.append(ResearchQuestion(
                id=q.get("id", len(questions) + 1),
                category=q.get("category", "general"),
                question=q.get("question", ""),
                status="pending",
                retry_count=0,
            ))

        if len(questions) >= 3:
            return questions

    except (json.JSONDecodeError, ValueError, KeyError) as e:
        print(f"  [WARNING] Failed to parse planner output: {e}")
        print(f"  [WARNING] Using default research questions.")

    # Fallback: default questions
    return _default_questions(company)


def _default_questions(company: str) -> list[ResearchQuestion]:
    """Generate default research questions if LLM parsing fails."""
    return [
        ResearchQuestion(
            id=1,
            category="core_business",
            question=f"What does {company} do? What is {company}'s business model and main products?",
            status="pending",
            retry_count=0,
        ),
        ResearchQuestion(
            id=2,
            category="tam",
            question=f"What is the total addressable market size for {company}'s industry?",
            status="pending",
            retry_count=0,
        ),
        ResearchQuestion(
            id=3,
            category="competitors",
            question=f"Who are the top competitors of {company} and how do they compare in market share?",
            status="pending",
            retry_count=0,
        ),
        ResearchQuestion(
            id=4,
            category="financials",
            question=f"What is {company}'s latest revenue, valuation, and funding history?",
            status="pending",
            retry_count=0,
        ),
        ResearchQuestion(
            id=5,
            category="risks",
            question=f"What regulatory issues, lawsuits, or risks does {company} face?",
            status="pending",
            retry_count=0,
        ),
    ]
