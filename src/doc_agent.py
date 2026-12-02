"""Bounded, single-document LangGraph agent with an LLM-selected search tool.

This is deliberately NOT a general autonomous agent: there is exactly one
read-only tool invocation at most, scoped to the current document ID. The
model may choose the search QUERY but can never choose a document/collection,
read files, call external APIs, or execute code. It may decline to search;
then the workflow abstains. Conversation memory is out of scope.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, TypedDict

from dotenv import load_dotenv

from src.agent_observability import AgentRunMetrics, emit_agent_metrics
from src.document_scope import collection_name_for
from src.llm_answer import INSUFFICIENT_EVIDENCE, generate_grounded_answer


MAX_QUESTION_LENGTH = 1200
MAX_SEARCH_LENGTH = 300

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_current_document",
        "description": (
            "Find excerpts from the currently selected uploaded document. "
            "Only use this tool for questions about that document. "
            "It cannot access other documents, URLs, or external services."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A concise semantic-search query for the user's question.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

PLANNER_PROMPT = (
    "You assist a user with their selected technical document. "
    "Call search_current_document exactly once with a short query to find "
    "evidence before answering. You cannot see other documents, "
    "execute code, or browse the web. Never invent retrieved results. "
    "Do not include a document ID or file path in tool arguments. "
    "If the question is unrelated, search only the selected document; "
    "the retriever may return no relevant evidence and the agent will abstain."
)


class AgentState(TypedDict, total=False):
    question: str
    document_id: str
    search_query: str | None
    documents: list[Any]
    answer: str
    tool_called: bool


def parse_search_tool_call(message: Any) -> str | None:
    """Accept only one valid search-current-document function call.

    Never trust model-generated collection names, paths, or tool parameters.
    A malformed/missing tool call fails closed rather than searching elsewhere.
    """
    calls = getattr(message, "tool_calls", None) or []
    if len(calls) != 1:
        return None
    function = getattr(calls[0], "function", None)
    if getattr(function, "name", None) != "search_current_document":
        return None
    try:
        arguments = json.loads(getattr(function, "arguments", ""))
    except (ValueError, TypeError):
        return None
    if not isinstance(arguments, dict) or set(arguments) != {"query"}:
        return None
    query = arguments["query"]
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= MAX_SEARCH_LENGTH:
        return None
    return query.strip()


def run_document_agent(
    question: str,
    *,
    document_id: str,
    client: Any = None,
    model: str | None = None,
    retriever: Callable[..., list[Any]] | None = None,
    generator: Callable[..., str] | None = None,
) -> dict:
    """Execute a short planner->tool->answer graph, scoped to one document.

    Injectable dependencies permit deterministic no-network unit tests.
    The answer generator is the SAME citation-checked function as the existing
    Generative RAG mode. No-evidence / unsupported tool requests abstain.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")
    if len(question) > MAX_QUESTION_LENGTH:
        raise ValueError("Question is too long for the agent.")
    collection_name_for(document_id)  # Reject invalid document IDs before LLM calls.
    load_dotenv()
    model = model or os.getenv("RAG_LLM_MODEL", "gpt-4o-mini")
    if client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Agent mode needs OPENAI_API_KEY in local .env (ollama for Ollama).")
        from openai import OpenAI
        client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            timeout=40,
            max_retries=1,
        )
    if retriever is None:
        from src.vector_store import retrieve_relevant_chunks
        retriever = retrieve_relevant_chunks
    if generator is None:
        generator = generate_grounded_answer

    from langgraph.graph import START, END, StateGraph

    metrics = AgentRunMetrics()

    def record_failure(stage: str) -> None:
        emit_agent_metrics(metrics.summary(status=f"{stage}_error"))

    def plan_search(state: AgentState) -> dict:
        try:
            with metrics.measure("planning"):
                completion = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": PLANNER_PROMPT},
                        {"role": "user", "content": state["question"]},
                    ],
                    tools=[SEARCH_TOOL],
                    tool_choice="required",
                )
        except Exception as exc:
            record_failure("planning")
            raise RuntimeError(
                "Agent tool planning failed. Check Ollama model/tool support and endpoint."
            ) from exc
        try:
            query = parse_search_tool_call(completion.choices[0].message)
        except (IndexError, AttributeError, TypeError):
            query = None
        return {"search_query": query}

    def plan_route(state: AgentState) -> str:
        return "search" if state.get("search_query") else "end"

    def search(state: AgentState) -> dict:
        # Document ID is supplied by the UI/session, never by the LLM.
        try:
            with metrics.measure("retrieval"):
                chunks = retriever(state["search_query"], document_id=state["document_id"])
        except Exception as exc:
            # Count an attempted tool invocation even when the backend fails.
            metrics.searched(0)
            record_failure("retrieval")
            # UI users must not see raw vector-store or backend diagnostics.
            raise RuntimeError(
                "Agent document search failed. Check the selected document index."
            ) from exc
        metrics.searched(len(chunks))
        return {"documents": chunks, "tool_called": True}

    def retrieval_route(state: AgentState) -> str:
        return "answer" if state.get("documents") else "end"

    def answer(state: AgentState) -> dict:
        try:
            with metrics.measure("generation"):
                generated = generator(state["question"], state["documents"])
        except Exception as exc:
            record_failure("generation")
            # Preserve the original exception as a cause for local debugging,
            # but return only a generic error to the Streamlit interface.
            raise RuntimeError(
                "Agent answer generation failed. Check the configured LLM and citations."
            ) from exc
        return {"answer": generated}

    graph = StateGraph(AgentState)
    graph.add_node("plan_search", plan_search)
    graph.add_node("search", search)
    graph.add_node("answer", answer)
    graph.add_edge(START, "plan_search")
    graph.add_conditional_edges("plan_search", plan_route, {"search": "search", "end": END})
    graph.add_conditional_edges("search", retrieval_route, {"answer": "answer", "end": END})
    graph.add_edge("answer", END)
    result = graph.compile().invoke(
        {"question": question.strip(), "document_id": document_id,
         "documents": [], "search_query": None, "tool_called": False,
         "answer": INSUFFICIENT_EVIDENCE},
        config={"recursion_limit": 8},
    )
    answer_text = result.get("answer", INSUFFICIENT_EVIDENCE)
    summary = metrics.summary(
        status="abstained" if answer_text == INSUFFICIENT_EVIDENCE else "answered"
    )
    emit_agent_metrics(summary)
    return {
        "answer": answer_text,
        "documents": result.get("documents", []),
        "search_query": result.get("search_query"),
        "tool_called": result.get("tool_called", False),
        "agent_metrics": summary,
    }
