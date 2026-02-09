# Autonomous Due Diligence Agent

An autonomous AI agent that performs comprehensive Level 1 investment screening on any target company. Given a company name and investment context, the agent independently plans a multi-step research strategy, executes live web searches, validates and cross-verifies findings, and produces a structured Investment Memo with citations.

This project addresses a real pain point in Venture Capital (VC), Private Equity (PE), and M&A workflows: analysts spend hours manually gathering data across dozens of browser tabs to evaluate potential investments. This agent automates that initial screening, delivering a structured report in minutes so human analysts can focus on high-level decision-making.

---

## Table of Contents

1. [Purpose and Motivation](#purpose-and-motivation)
2. [How It Works](#how-it-works)
3. [Architecture](#architecture)
4. [Key Agentic Features](#key-agentic-features)
5. [Technology Stack](#technology-stack)
6. [Project Structure](#project-structure)
7. [Prerequisites](#prerequisites)
8. [Installation](#installation)
9. [Usage](#usage)
10. [Configuration](#configuration)
11. [Sample Output](#sample-output)
12. [Design Decisions](#design-decisions)
13. [License](#license)

---

## Purpose and Motivation

In investment due diligence, the first step is always a "deep dive" into the target company. This involves answering questions like:

- What does the company do and what is its business model?
- How large is the total addressable market (TAM)?
- Who are the main competitors and what are the company's competitive advantages?
- What are the latest revenue figures, valuation, and funding history?
- Are there regulatory issues, lawsuits, or other material risks?

Human analysts typically research these questions manually, opening dozens of tabs, cross-referencing sources, and compiling notes into a memo. This process takes hours per company.

**This agent automates the entire Level 1 screening workflow.** It decomposes the analysis into discrete research questions, executes web searches for each, validates the quality of results, autonomously refines failing queries, cross-verifies numerical claims, and synthesizes everything into a professional Investment Memo.

---

## How It Works

The agent follows a four-phase pipeline implemented as a LangGraph state machine:

### Phase 1: Planning and Decomposition

The Planner node receives the user's high-level request (e.g., "Analyze Stripe for a potential Series E investment") and uses the LLM to decompose it into five specific, search-engine-friendly research questions, one for each critical area: core business, TAM, competitors, financials, and risks.

### Phase 2: Execution and Tool Use

The Worker node iterates through each research question and executes web searches using the Tavily API. For risk-related questions, it uses a news-oriented search to capture recent developments. Results are cleaned, truncated, and stored in the shared agent state.

### Phase 3: Autonomous Review and Refinement

The Critic node evaluates every search result for quality and relevance. This is where the two key agentic features operate:

- **Query Refinement**: If a result is empty, off-topic, or too vague, the Critic generates a refined search query using synonyms or broader terms and routes it back to the Worker for a second attempt. A configurable retry limit prevents infinite loops.

- **Fact Verification**: If a result contains important numerical claims (revenue, valuation, market size), the Critic triggers a verification search from a different angle to cross-check the data. Confidence levels (high, medium, low) are assigned based on whether the numbers corroborate.

### Phase 4: Synthesis and Report Generation

The Writer node takes all verified facts, raw search results, and source URLs, and synthesizes them into a structured Investment Memo in Markdown format. The memo includes an executive summary, company overview, market opportunity, competitive landscape, financial overview, risk factors, suggested questions for management, and a numbered list of all sources.

---

## Architecture

```
User Input: "Analyze Stripe for Series E investment"
     |
     v
+-----------+
|  PLANNER  |  -->  Generates 5 research questions
+-----+-----+
      |
      v
+-----------+
|  WORKER   |<---------+  Executes web searches (Tavily)
+-----+-----+          |
      |                 |  retry with
      v                 |  refined query
+-----------+           |
|  CRITIC   |-----------+  (if results are empty or weak)
+-----+-----+
      |  (all results validated and fact-checked)
      v
+-----------+
|  WRITER   |  -->  Final Investment Memo (Markdown)
+-----------+
```

The graph is built with LangGraph's `StateGraph`. The Critic-to-Worker edge is a **conditional edge**: it routes back to the Worker when results need refinement, or forward to the Writer when all results are validated. This creates the autonomous retry loop that distinguishes this system from a simple sequential pipeline.

---

## Key Agentic Features

### Feature A: Autonomous Query Refinement

When the Critic detects that a search result is empty, contains "no results found" signals, or is too vague to be useful, it does not give up. Instead, it generates a refined search query using different phrasing, synonyms, or broader terms, and sends it back to the Worker node. This retry loop runs up to a configurable maximum (default: 2 iterations) to prevent runaway execution.

**Example**: If searching "Stripe 2025 revenue" returns no results, the Critic autonomously refines the query to "Stripe latest annual revenue" and retries.

### Feature B: Self-Reflective Fact Checking

Before finalizing results, the Critic identifies numerical claims (revenue figures, valuations, market sizes) and triggers a secondary verification search from a different angle. It then compares the numbers found in both the original and verification results:

- If numbers match across sources, the fact is marked as **high confidence**.
- If numbers conflict, the fact is flagged as **low confidence** so the Writer can note the discrepancy.
- If no direct numerical comparison is possible, the fact is marked as **medium confidence**.

---

## Technology Stack

| Component | Technology | Role |
|-----------|-----------|------|
| Orchestration | LangGraph | State machine with conditional edges for the retry loop |
| LLM | Ollama (llama3.1:8b) | Local inference, no API costs, data stays on-device |
| Web Search | Tavily API | AI-optimized search with built-in answer summaries |
| Web UI | Streamlit | Interactive browser interface with live progress |
| Configuration | python-dotenv | Environment variable and API key management |
| State Schema | Python TypedDict | Typed shared state with list-merge reducers |

---

## Project Structure

```
The_Autonomous_Due_Diligence_Agent/
|-- .env                          # API keys (TAVILY_API_KEY)
|-- .gitignore
|-- requirements.txt              # Python dependencies
|-- config.py                     # Settings and environment configuration
|-- main.py                       # CLI entry point
|-- app.py                        # Streamlit web UI
|
|-- agent/
|   |-- state.py                  # AgentState TypedDict (shared state schema)
|   |-- graph.py                  # LangGraph graph definition and compilation
|   |-- nodes/
|   |   |-- planner.py            # Decomposes goal into research questions
|   |   |-- worker.py             # Executes web searches via Tavily
|   |   |-- critic.py             # Validates results, refines queries, fact-checks
|   |   +-- writer.py             # Generates the final Investment Memo
|   +-- tools/
|       |-- search.py             # Tavily search wrapper with error handling
|       +-- utils.py              # Text cleaning, number extraction, validation
|
|-- prompts/
|   |-- planner_prompt.py         # System prompt for the planning phase
|   |-- critic_prompt.py          # System prompt for review and validation
|   +-- writer_prompt.py          # System prompt for memo generation
|
+-- output/                       # Generated reports are saved here
```

---

## Prerequisites

1. **Python 3.10 or higher**
2. **Ollama** installed and running locally (download from https://ollama.com/download)
3. **Tavily API Key** (free tier provides 1000 searches per month at https://tavily.com)

### Setting Up Ollama

```bash
# After installing Ollama, pull the required model:
ollama pull llama3.1:8b

# Verify the model is available:
ollama list
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/PirMustafa/the_autonomous_due_diligence_agent.git
cd the_autonomous_due_diligence_agent

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# Install dependencies
pip install -r requirements.txt

# Configure your Tavily API key
# Open .env and set: TAVILY_API_KEY=tvly-your-key-here
```

---

## Usage

### Command Line (Interactive)

```bash
python main.py
```

The agent will prompt you for the company name, website, and investment context.

### Command Line (Direct Arguments)

```bash
python main.py --company "Stripe" --url "stripe.com" --context "Series E investment"
```

### Streamlit Web Interface

```bash
streamlit run app.py
```

Opens a browser interface at `http://localhost:8501` with an input form, live agent progress logs, the rendered report, and a download button.

---

## Configuration

All settings are managed through the `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `TAVILY_API_KEY` | (required) | Tavily search API key |
| `OLLAMA_MODEL` | `llama3.1:8b` | Ollama model name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `MAX_RETRIES` | `2` | Maximum query refinement iterations |
| `MAX_SEARCH_RESULTS` | `5` | Number of results per search query |

---

## Sample Output

The agent produces a Markdown Investment Memo with the following sections:

1. **Executive Summary** - Preliminary recommendation (Proceed / Proceed with Caution / Pass)
2. **Company Overview** - Business model, products, leadership, founding details
3. **Market Opportunity** - TAM with figures, growth trends, market drivers
4. **Competitive Landscape** - Top 3-5 competitors, competitive moats, risks
5. **Financial Overview** - Revenue, valuation, latest funding round, growth metrics
6. **Risk Factors** - Regulatory, legal, market, operational, and technology risks
7. **Key Questions for Management** - Follow-up items for human analysts
8. **Sources** - Numbered list of all URLs cited in the analysis

Reports are automatically saved to the `output/` directory with timestamped filenames.

---

## Design Decisions

**Why LangGraph over a simple chain?** The Critic-to-Worker retry loop requires conditional routing and cycles in the execution graph. LangGraph's `StateGraph` with conditional edges supports this natively, whereas a simple LangChain sequential chain cannot loop back.

**Why Ollama instead of OpenAI?** Running the LLM locally eliminates API costs, keeps sensitive company research data on the user's machine, and removes rate-limiting concerns. The `llama3.1:8b` model provides sufficient reasoning quality for planning, evaluation, and report writing.

**Why Tavily for search?** Tavily is purpose-built for AI agents. It returns clean text content (no HTML parsing required), provides an optional AI-generated answer summary per query, and supports advanced search depth for more thorough results.

**Why typed state with reducers?** LangGraph's `Annotated` fields with list-merge reducers allow each node to append to shared lists (search results, verified facts, log messages) without overwriting data from previous iterations. This is essential for the multi-iteration retry loop.

---

## License

MIT License. Built for educational and research purposes.
