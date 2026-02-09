"""
Critic Node — Step 3 of the Due Diligence Agent.

Validates search results, triggers query refinement (Feature A),
and performs fact-checking on numerical claims (Feature B).

This is the "brain" that makes the agent truly autonomous.
"""

import json
from langchain_ollama import ChatOllama
from agent.state import AgentState, ResearchQuestion, VerifiedFact
from agent.tools.search import web_search
from agent.tools.utils import is_empty_or_useless, extract_numbers, truncate
from prompts.critic_prompt import CRITIC_SYSTEM_PROMPT, CRITIC_USER_PROMPT
from config import CRITIC_MODEL, OLLAMA_BASE_URL, MAX_RETRIES


def critic_node(state: AgentState) -> dict:
    """
    Critic node: reviews results, triggers refinement and fact-checking.
    
    Feature A — Autonomous Query Refinement:
        If results are empty/weak, generates better queries and sends back to Worker.
    
    Feature B — Self-Reflective Fact Checking:
        Cross-verifies numerical claims from a different source.
    
    Reads: search_results, research_questions, iteration
    Writes: verified_facts, questions_to_retry, current_phase, iteration, messages
    """
    search_results = state.get("search_results", [])
    all_questions = state.get("research_questions", [])
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", MAX_RETRIES)

    print(f"\n{'='*60}")
    print(f"[CRITIC] Reviewing {len(search_results)} results (iteration {iteration + 1})...")
    print(f"{'='*60}")

    # Build a question lookup
    q_map = {q["id"]: q for q in all_questions}

    # --- STEP 1: Quick validation (heuristic) ---
    valid_results = []
    weak_results = []

    for sr in search_results:
        if is_empty_or_useless(sr["content"]):
            weak_results.append(sr)
            print(f"  [FAIL] Q{sr['question_id']}: Empty/useless result")
        else:
            valid_results.append(sr)
            print(f"  [OK] Q{sr['question_id']}: Result looks useful ({len(sr['content'])} chars)")

    # --- STEP 2: LLM-based deep review ---
    # Use the LLM to evaluate quality and suggest refinements
    llm_review = _llm_review(state, valid_results + weak_results, q_map)

    # --- STEP 3: Process LLM review decisions ---
    verified_facts = []
    questions_to_retry = []

    for review in llm_review:
        qid = review.get("question_id")
        verdict = review.get("verdict", "ACCEPT")
        question_obj = q_map.get(qid)

        if verdict == "RETRY" and question_obj and question_obj.get("retry_count", 0) < max_iterations:
            # --- FEATURE A: Query Refinement ---
            refined_query = review.get("refined_query", "")
            if refined_query:
                print(f"  [RETRY] Q{qid}: Refined query: '{refined_query}'")
                retry_q = ResearchQuestion(
                    id=qid,
                    category=question_obj["category"],
                    question=refined_query,
                    status="needs_refinement",
                    retry_count=question_obj.get("retry_count", 0) + 1,
                )
                questions_to_retry.append(retry_q)
        else:
            # Accept the result — find matching search result
            matching_sr = next(
                (sr for sr in search_results if sr["question_id"] == qid), None
            )
            if matching_sr and matching_sr["content"]:
                category = question_obj["category"] if question_obj else "general"
                verified_facts.append(VerifiedFact(
                    category=category,
                    claim=truncate(matching_sr["content"], 500),
                    evidence=matching_sr["content"],
                    sources=matching_sr["sources"],
                    confidence="medium",
                ))

    # --- STEP 4: FEATURE B - Fact Verification ---
    facts_to_verify = []
    for review in llm_review:
        facts_to_verify.extend(review.get("facts_to_verify", []))

    if facts_to_verify:
        print(f"\n  [FACT CHECK] Verifying {len(facts_to_verify)} numerical claims...")
        verified_facts = _verify_facts(verified_facts, facts_to_verify)

    # --- Decide next phase ---
    if questions_to_retry:
        next_phase = "researching"  # Go back to worker
        print(f"\n  [ROUTING] Sending {len(questions_to_retry)} questions back for refinement")
    else:
        next_phase = "writing"  # All done, proceed to writer
        print(f"\n  [OK] All results validated. Proceeding to report generation.")

    return {
        "verified_facts": verified_facts,
        "questions_to_retry": questions_to_retry,
        "current_phase": next_phase,
        "iteration": iteration + 1,
        "messages": [
            f"Critic reviewed {len(search_results)} results: "
            f"{len(verified_facts)} verified, {len(questions_to_retry)} to retry"
        ],
    }


def _llm_review(
    state: AgentState,
    results: list,
    q_map: dict,
) -> list[dict]:
    """Use the LLM to evaluate search results quality."""
    company = state.get("company", "Unknown")

    # Build results summary for the prompt
    summaries = []
    for sr in results:
        q = q_map.get(sr["question_id"])
        q_text = q["question"] if q else f"Question {sr['question_id']}"
        content_preview = truncate(sr["content"], 500) if sr["content"] else "(empty)"
        summaries.append(
            f"Question {sr['question_id']} [{q['category'] if q else 'unknown'}]: {q_text}\n"
            f"Search Query: {sr['query']}\n"
            f"Result: {content_preview}\n"
            f"Sources: {', '.join(sr['sources'][:3]) if sr['sources'] else 'None'}"
        )

    results_summary = "\n\n---\n\n".join(summaries)

    user_msg = CRITIC_USER_PROMPT.format(
        company=company,
        results_summary=results_summary,
    )

    try:
        llm = ChatOllama(
            model=CRITIC_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.2,
        )

        response = llm.invoke([
            {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ])

        # Parse JSON from response
        text = response.content.strip()
        start = text.find('[')
        end = text.rfind(']') + 1
        if start != -1 and end > start:
            return json.loads(text[start:end])

    except Exception as e:
        print(f"  [WARNING] LLM review failed: {e}. Accepting all results.")

    # Fallback: accept everything
    return [
        {"question_id": sr["question_id"], "verdict": "ACCEPT", "facts_to_verify": []}
        for sr in results
    ]


def _verify_facts(
    verified_facts: list[VerifiedFact],
    facts_to_verify: list[dict],
) -> list[VerifiedFact]:
    """
    Feature B: Cross-verify numerical claims by searching from a different angle.
    Updates confidence levels based on verification results.
    """
    for fact in facts_to_verify:
        claim = fact.get("claim", "")
        verification_query = fact.get("verification_query", "")

        if not verification_query:
            continue

        print(f"     [VERIFY] Claim: '{claim}'")
        print(f"        Query: '{verification_query}'")

        result = web_search(verification_query, max_results=3)

        if result.get("answer") or result.get("results"):
            # Check if the verification supports or contradicts the claim
            verification_text = result.get("answer", "")
            if not verification_text:
                verification_text = " ".join(
                    r.get("content", "") for r in result.get("results", [])
                )

            # Extract numbers from both claim and verification
            claim_numbers = extract_numbers(claim)
            verify_numbers = extract_numbers(verification_text)

            if claim_numbers and verify_numbers:
                # Numbers found in both — check for overlap
                overlap = set(n.lower() for n in claim_numbers) & set(
                    n.lower() for n in verify_numbers
                )
                if overlap:
                    print(f"        [VERIFIED] Numbers match: {overlap}")
                    _update_confidence(verified_facts, claim, "high")
                else:
                    print(f"        [MISMATCH] Numbers differ: {claim_numbers} vs {verify_numbers}")
                    _update_confidence(verified_facts, claim, "low")
            else:
                print(f"        [INFO] Verification found related info (no exact number match)")
                _update_confidence(verified_facts, claim, "medium")
        else:
            print(f"        [FAIL] Could not verify - no results")
            _update_confidence(verified_facts, claim, "low")

    return verified_facts


def _update_confidence(
    verified_facts: list[VerifiedFact],
    claim: str,
    confidence: str,
) -> None:
    """Update the confidence level of a verified fact."""
    claim_lower = claim.lower()
    for fact in verified_facts:
        if claim_lower in fact.get("claim", "").lower() or claim_lower in fact.get("evidence", "").lower():
            fact["confidence"] = confidence
            return
