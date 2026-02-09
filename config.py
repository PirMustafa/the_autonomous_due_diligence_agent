"""
Configuration settings for the Autonomous Due Diligence Agent.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── Ollama Settings ───────────────────────────────────────────────
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Use a stronger model for planning/writing, lighter for worker tasks
PLANNER_MODEL = OLLAMA_MODEL
WORKER_MODEL = OLLAMA_MODEL
CRITIC_MODEL = OLLAMA_MODEL
WRITER_MODEL = OLLAMA_MODEL

# ─── Tavily Settings ──────────────────────────────────────────────
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# ─── Agent Settings ───────────────────────────────────────────────
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))
MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "5"))

# ─── Output Settings ──────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
