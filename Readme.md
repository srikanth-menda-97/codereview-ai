# CodeReviewAI — Multi-Agent Code Review System

An autonomous multi-agent system that reviews GitHub Pull Requests by analyzing code diffs, retrieving relevant documentation via RAG, and providing structured, actionable feedback.

## Architecture

```
┌─────────────────────────────────────────────────┐
│                  Orchestrator                    │
│               (LangGraph Agent)                  │
├────────────┬──────────────┬─────────────────────┤
│            │              │                     │
▼            ▼              ▼                     ▼
┌────────┐ ┌──────────┐ ┌──────────┐  ┌──────────────┐
│  Diff  │ │ Context  │ │  Review  │  │  Evaluation  │
│Analyzer│ │  Agent   │ │  Agent   │  │   Pipeline   │
│        │ │  (RAG)   │ │          │  │   (MLflow)   │
└────────┘ └──────────┘ └──────────┘  └──────────────┘
     │           │             │              │
     ▼           ▼             ▼              ▼
  Parse PR   FAISS Index   Synthesize    Track Quality
  Diffs      + Repo Docs   Feedback      Metrics
```

## Tech Stack

- **Orchestration**: LangGraph
- **LLM**: Google Gemini 2.0 Flash (free tier) / OpenAI GPT-4o (optional)
- **RAG**: FAISS + LangChain
- **Tracking**: MLflow
- **GitHub Integration**: PyGithub
- **Language**: Python 3.10+

## Project Structure

```
codereview-ai/
├── config/           # Configuration and settings
│   └── settings.py
├── core/             # Core utilities - GitHub client, diff parser
│   ├── github_client.py
│   └── diff_parser.py
├── agents/           # LangGraph agents
│   ├── orchestrator.py
│   ├── diff_analyzer.py
│   ├── context_agent.py
│   └── review_agent.py
├── rag/              # RAG pipeline
│   ├── indexer.py
│   └── retriever.py
├── evaluation/       # Evaluation pipeline
│   ├── evaluator.py
│   └── metrics.py
├── tests/            # Test suite
├── main.py           # CLI entry point
└── requirements.txt
```

## Setup

```bash
# Clone the repo
git clone https://github.com/srikanth-menda-97/codereview-ai.git
cd codereview-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Set environment variables
cp .env.example .env
# Add your GITHUB_TOKEN and LLM API key to .env

# Run a review
python main.py review --repo owner/repo --pr 123
```

## Usage

```bash
# Review a specific PR
python main.py review --repo facebook/react --pr 28000

# Review with RAG context (index repo docs first)
python main.py index --repo owner/repo
python main.py review --repo owner/repo --pr 123 --use-rag

# Run evaluation against labeled PRs
python main.py evaluate --dataset evaluation/labeled_prs.json
```
