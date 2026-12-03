"""Source-grounded, extractive answers with relevance-based abstention."""

from __future__ import annotations

from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.documents import Document

from src.llm_answer import generate_grounded_answer


def retrieve_relevant_chunks(question, *, document_id):
    # Keep Torch/Chroma imports out of the lightweight hosted entrypoint.
    from src.vector_store import retrieve_relevant_chunks as local_retrieve
    return local_retrieve(question, document_id=document_id)


def format_context(documents: List[Document]) -> str:
    formatted_chunks = []
    for document in documents:
        source = document.metadata.get("source", "unknown")
        chunk_id = document.metadata.get("chunk_id", "unknown")
        formatted_chunks.append(
            f"[Source: {source} | Chunk: {chunk_id}]\n{document.page_content}"
        )
    return "\n\n---\n\n".join(formatted_chunks)


def create_extractive_answer(question: str, documents: List[Document]) -> str:
    """Show excerpts only when relevant, not an invented LLM answer."""
    if not documents:
        return (
            "I could not find sufficiently relevant information in the "
            "current document. Please rephrase your question or upload "
            "a document covering this topic."
        )

    answer_parts = [
        "Based on the uploaded document, the most relevant information is:"
    ]
    for index, document in enumerate(documents[:3], start=1):
        source = document.metadata.get("source", "unknown")
        chunk_id = document.metadata.get("chunk_id", "unknown")
        content = document.page_content.strip()
        answer_parts.append(
            f"\n{index}. From `{source}`, chunk {chunk_id}:\n{content[:700]}"
        )

    answer_parts.append(
        "\nNote: These are retrieved excerpts using local embeddings, "
        "not an LLM-generated answer. Relevance filtering is heuristic."
    )
    return "\n".join(answer_parts)


def answer_question(
    question: str, *, document_id: str, mode: str = "extractive", retriever=None
) -> dict:
    """Answer from the active document using one of three opt-in modes."""
    if mode not in {"extractive", "generative", "agent"}:
        raise ValueError("mode must be extractive, generative or agent")

    tool_query = None
    tool_called = False
    if mode == "agent":
        from src.doc_agent import run_document_agent
        agent_result = (
            run_document_agent(question, document_id=document_id)
            if retriever is None
            else run_document_agent(question, document_id=document_id, retriever=retriever)
        )
        relevant_chunks = agent_result["documents"]
        answer = agent_result["answer"]
        tool_query = agent_result["search_query"]
        tool_called = agent_result["tool_called"]
        agent_metrics = agent_result.get("agent_metrics")
    else:
        relevant_chunks = (retriever or retrieve_relevant_chunks)(question, document_id=document_id)
        if mode == "generative":
            answer = generate_grounded_answer(question, relevant_chunks)
        else:
            answer = create_extractive_answer(question, relevant_chunks)

    sources = []
    for document in relevant_chunks:
        sources.append({
            "source": document.metadata.get("source", "unknown"),
            "chunk_id": document.metadata.get("chunk_id", "unknown"),
            "page": document.metadata.get("page"),
            "preview": document.page_content[:300],
            "relevance_score": document.metadata.get("relevance_score"),
        })
    result = {"answer": answer, "sources": sources, "mode": mode}
    if mode == "agent":
        result.update({"agent_search_query": tool_query, "agent_tool_called": tool_called})
        if agent_metrics is not None:
            result["agent_metrics"] = agent_metrics
    return result
