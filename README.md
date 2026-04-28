# AI Investigation & Research Assistant (Agentic RAG System)

This project is an AI-powered research and investigation assistant designed to simulate how modern AI systems combine retrieval, reasoning, and tool usage to answer complex real-world questions.

It demonstrates an agentic Retrieval-Augmented Generation (RAG) architecture that integrates vector search, multi-step reasoning, and structured evaluation to improve reliability and reduce hallucinations.

## Key Features

- Retrieval-Augmented Generation (RAG) pipeline using vector search
- Multi-step reasoning workflow for complex query decomposition
- Tool-using AI agent (retrieval + synthesis + structured response generation)
- Context management system for multi-turn interactions
- Basic evaluation layer for hallucination detection and response consistency
- Modular architecture designed for extensibility (agents, tools, retrievers)

## System Design

![Architecture Diagram](architecture.svg)

## Goals

- Demonstrate production-style AI system design
- Explore agent-like behavior using LLMs
- Improve reliability through evaluation and structured context engineering
- Showcase real-world RAG + tool-use architecture patterns

## Tech Stack

- Python
- FastAPI (optional API layer)
- FAISS / ChromaDB (vector store)
- OpenAI / local LLMs (optional abstraction layer)
- Sentence Transformers (embeddings)

## Project Structure

```
ai-investigation-assistant/
│
├── app.py              # Main entry point (CLI + optional FastAPI)
├── retriever.py        # FAISS-backed vector retrieval
├── embedder.py         # Sentence-transformer embedding utility
├── agent.py            # Query planner / reasoning agent
├── evaluator.py        # Hallucination detection & response scoring
├── data/
│   └── docs.txt        # Knowledge base documents
├── requirements.txt
└── README.md
```

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Set your OpenAI API key

```bash
export OPENAI_API_KEY="sk-..."
```

If no key is set, the system falls back to a context-only mock response.

### 3. Run the assistant

```bash
python app.py
```

You will be dropped into an interactive CLI loop. Type a question and press Enter.

### 4. (Optional) Run the FastAPI server

```bash
uvicorn app:api --reload
```

Then POST to `http://localhost:8000/ask` with JSON body `{"question": "your question"}`.

## Example Interaction

```
You: What is retrieval-augmented generation?

[Agent] Query classified as: simple
[Retriever] Found 3 relevant chunks (top score: 0.87)
[Evaluator] Hallucination score: 0.12 | Length OK | Context overlap: HIGH

Answer:
Retrieval-Augmented Generation (RAG) combines a retrieval system with a
generative language model. Instead of relying solely on the model's parametric
knowledge, RAG fetches relevant documents from a vector store and provides them
as context, grounding the answer in retrieved evidence and reducing hallucinations.

Hallucination Risk: LOW (score: 0.12)
```

## Evaluation Layer

The evaluator scores each response on three axes:

| Metric | Description |
|---|---|
| **Length check** | Flags suspiciously short or empty responses |
| **Context overlap** | Measures token-level overlap between response and retrieved chunks |
| **Hallucination score** | `1 - overlap_ratio`; higher means less grounded in retrieved context |

A score below `0.4` is flagged as LOW risk; above `0.7` is flagged as HIGH risk.

## Note

This project is built as part of an exploration of production AI systems, agentic workflows, and retrieval-based architectures.
