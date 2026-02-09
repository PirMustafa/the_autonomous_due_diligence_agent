"""
LangGraph Graph Definition — The orchestration layer.

Defines the state machine that connects:
  Planner → Worker → Critic → (conditional loop back to Worker OR forward to Writer)

This implements the full agentic loop with:
  - Feature A: Autonomous Query Refinement (Critic → Worker retry loop)
  - Feature B: Self-Reflective Fact Checking (inside Critic node)
"""

from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.nodes.planner import planner_node
from agent.nodes.worker import worker_node
from agent.nodes.critic import critic_node
from agent.nodes.writer import writer_node
from config import MAX_RETRIES


def should_continue_or_write(state: AgentState) -> str:
    """
    Conditional edge after the Critic node.
    
    Routes to:
      - "worker" if there are questions that need refinement (retry loop)
      - "writer" if all results are validated (proceed to report)
    
    Also enforces max_iterations to prevent infinite loops.
    """
    questions_to_retry = state.get("questions_to_retry", [])
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", MAX_RETRIES)

    if questions_to_retry and iteration < max_iterations:
        print(f"\n  [ROUTING] Back to WORKER (iteration {iteration + 1}/{max_iterations})")
        return "worker"
    else:
        if iteration >= max_iterations and questions_to_retry:
            print(f"\n  [WARNING] Max iterations ({max_iterations}) reached. Proceeding with available data.")
        print(f"\n  [ROUTING] Forward to WRITER")
        return "writer"


def build_graph() -> StateGraph:
    """
    Build and compile the LangGraph state machine.

    Graph structure:
    
        START
          │
          ▼
       [planner]
          │
          ▼
       [worker] ◄──────┐
          │              │
          ▼              │ retry (refined query)
       [critic] ────────┘
          │
          ▼ (all validated)
       [writer]
          │
          ▼
         END
    """
    # Create the graph with our state schema
    graph = StateGraph(AgentState)

    # ─── Add nodes ────────────────────────────────────────
    graph.add_node("planner", planner_node)
    graph.add_node("worker", worker_node)
    graph.add_node("critic", critic_node)
    graph.add_node("writer", writer_node)

    # ─── Define edges ────────────────────────────────────
    # Start → Planner
    graph.set_entry_point("planner")

    # Planner → Worker (always)
    graph.add_edge("planner", "worker")

    # Worker → Critic (always)
    graph.add_edge("worker", "critic")

    # Critic → Worker OR Writer (conditional)
    graph.add_conditional_edges(
        "critic",
        should_continue_or_write,
        {
            "worker": "worker",
            "writer": "writer",
        },
    )

    # Writer → END
    graph.add_edge("writer", END)

    return graph.compile()


def run_due_diligence(
    company: str,
    company_url: str = "",
    investment_context: str = "",
) -> dict:
    """
    Main entry point: run the full due diligence pipeline.
    
    Args:
        company: Company name (e.g. "Stripe")
        company_url: Company website (e.g. "stripe.com")
        investment_context: Investment context (e.g. "Series E investment")
    
    Returns:
        The final agent state containing the report and all intermediate data.
    """
    print(f"\n{'#'*60}")
    print(f"#  AUTONOMOUS DUE DILIGENCE AGENT")
    print(f"#  Target: {company}")
    print(f"#  Context: {investment_context}")
    print(f"{'#'*60}")

    # Initialize the state
    initial_state = {
        "company": company,
        "company_url": company_url,
        "investment_context": investment_context,
        "research_questions": [],
        "search_results": [],
        "verified_facts": [],
        "questions_to_retry": [],
        "report": "",
        "current_phase": "planning",
        "iteration": 0,
        "max_iterations": MAX_RETRIES,
        "messages": [],
    }

    # Build and run the graph
    app = build_graph()
    final_state = app.invoke(initial_state)

    print(f"\n{'#'*60}")
    print(f"#  ANALYSIS COMPLETE")
    print(f"#  Phases completed: {final_state.get('iteration', 0) + 1}")
    print(f"#  Facts verified: {len(final_state.get('verified_facts', []))}")
    print(f"{'#'*60}")

    return final_state
