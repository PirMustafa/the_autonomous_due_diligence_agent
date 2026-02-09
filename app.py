"""
Streamlit UI — Web interface for the Autonomous Due Diligence Agent.

Run with:
    streamlit run app.py
"""

import streamlit as st
import sys
import os
import time
from io import StringIO
from contextlib import redirect_stdout

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from agent.graph import run_due_diligence


# ─── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="Due Diligence Agent",
    page_icon="DD",
    layout="wide",
)

# ─── Custom CSS ───────────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .report-container {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 20px;
        margin-top: 20px;
    }
    .status-box {
        padding: 10px 15px;
        border-radius: 5px;
        margin: 5px 0;
        font-family: monospace;
        font-size: 0.85em;
    }
</style>
""", unsafe_allow_html=True)


# ─── Header ──────────────────────────────────────────────
st.title("Autonomous Due Diligence Agent")
st.markdown(
    "AI-powered investment research that plans, searches, validates, and writes "
    "a comprehensive **Investment Memo** in minutes."
)

# ─── Sidebar ─────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")
    st.markdown("---")
    
    st.subheader("Model Info")
    from config import OLLAMA_MODEL, OLLAMA_BASE_URL
    st.info(f"**Model:** {OLLAMA_MODEL}\n\n**URL:** {OLLAMA_BASE_URL}")
    
    st.markdown("---")
    st.subheader("How it works")
    st.markdown("""
    1. **Planner** - Decomposes your request into 5 research questions
    2. **Worker** - Searches the web for each question
    3. **Critic** - Validates results and refines queries if needed
    4. **Writer** - Generates a structured Investment Memo
    """)
    
    st.markdown("---")
    st.subheader("Architecture")
    st.code("""
    Planner → Worker → Critic
                  ↑        ↓
                  └── retry ┘
                       ↓
                    Writer → Report
    """, language=None)


# ─── Main Input Form ─────────────────────────────────────
st.markdown("---")

col1, col2 = st.columns([2, 1])

with col1:
    company = st.text_input(
        "Company Name",
        placeholder="e.g. Stripe, Databricks, SpaceX",
    )

with col2:
    company_url = st.text_input(
        "Website URL",
        placeholder="e.g. stripe.com",
    )

investment_context = st.text_input(
    "Investment Context",
    placeholder="e.g. Series E investment, Pre-IPO analysis, Acquisition target",
)

# ─── Run Button ──────────────────────────────────────────
run_button = st.button("Run Due Diligence Analysis", type="primary", use_container_width=True)

if run_button:
    if not company:
        st.error("Please enter a company name.")
    else:
        if not investment_context:
            investment_context = f"General due diligence analysis of {company}"

        # Progress tracking
        progress_bar = st.progress(0, text="Initializing agent...")
        status_container = st.container()
        
        with status_container:
            st.markdown("### Agent Progress")
            log_area = st.empty()

        # Capture stdout for live logging
        log_messages = []

        class StreamCapture:
            """Capture print statements and display them in Streamlit."""
            def __init__(self):
                self.logs = []
            
            def write(self, text):
                if text.strip():
                    self.logs.append(text.strip())
                    # Update the log display
                    log_text = "\n".join(self.logs[-20:])  # Show last 20 lines
                    log_area.code(log_text, language=None)
                sys.__stdout__.write(text)
            
            def flush(self):
                sys.__stdout__.flush()

        capture = StreamCapture()
        old_stdout = sys.stdout

        try:
            sys.stdout = capture

            # Update progress through phases
            progress_bar.progress(10, text="Phase 1/4: Planning research strategy...")
            
            final_state = run_due_diligence(
                company=company,
                company_url=company_url,
                investment_context=investment_context,
            )

            progress_bar.progress(100, text="Analysis complete.")

        except Exception as e:
            progress_bar.progress(0, text="Error occurred.")
            st.error(f"Error: {str(e)}\n\nMake sure Ollama is running and your Tavily API key is set.")
            final_state = None

        finally:
            sys.stdout = old_stdout

        # ─── Display Results ──────────────────────────────
        if final_state and final_state.get("report"):
            st.markdown("---")
            st.markdown("### Investment Memo")
            
            report = final_state["report"]
            
            # Display the report
            st.markdown(report)

            # Download button
            st.download_button(
                label="Download Report (Markdown)",
                data=report,
                file_name=f"{company.lower().replace(' ', '_')}_due_diligence.md",
                mime="text/markdown",
                use_container_width=True,
            )

            # ─── Metadata ────────────────────────────────
            st.markdown("---")
            st.markdown("### Analysis Metadata")
            
            meta_col1, meta_col2, meta_col3 = st.columns(3)
            
            with meta_col1:
                st.metric("Research Questions", len(final_state.get("research_questions", [])))
            with meta_col2:
                st.metric("Facts Verified", len(final_state.get("verified_facts", [])))
            with meta_col3:
                st.metric("Iterations", final_state.get("iteration", 0) + 1)

            # Show verified facts with confidence
            if final_state.get("verified_facts"):
                with st.expander("Verified Facts Detail"):
                    for fact in final_state["verified_facts"]:
                        conf = fact.get("confidence", "medium")
                        badge = {"high": "[HIGH]", "medium": "[MEDIUM]", "low": "[LOW]"}.get(conf, "[MEDIUM]")
                        st.markdown(f"**{badge} [{conf.upper()}]** {fact['category'].upper()}")
                        st.markdown(f"> {fact['claim'][:200]}...")
                        if fact.get("sources"):
                            st.caption(f"Sources: {', '.join(fact['sources'][:3])}")
                        st.markdown("---")

        elif final_state:
            st.warning("The agent completed but no report was generated. Check the logs above.")


# ─── Footer ──────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Built with LangGraph + Ollama + Tavily | "
    "Autonomous Due Diligence Agent — AI-Powered Investment Research"
)
