"""Document-scoped retrieval with optional LLM-grounded question answering."""

import os
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.document_scope import new_document_id
from src.config import MIN_RELEVANCE_SCORE
from src.rag_chain import answer_question
from src.text_splitter import split_documents
from src.hosted_demo import (
    hosted_demo_enabled,
    hosted_demo_issues,
    load_streamlit_secrets,
    permitted_question,
    permitted_upload,
    valid_access_code,
)


def main(*, render_lite=False):
    st.set_page_config(
        page_title="Technical Documentation Search Assistant",
        layout="wide",
    )
    hosted = hosted_demo_enabled()
    if render_lite and not hosted:
        st.error("The lightweight demo requires hosted controls.")
        return
    if render_lite:
        from src.render_store import (
            MAX_RENDER_UPLOAD_BYTES, RENDER_MIN_RELEVANCE_SCORE, RenderIndex, read_render_text,
        )
        from langchain_core.documents import Document
    else:
        from src.document_loader import load_document, save_uploaded_file
        from src.vector_store import create_vector_store
    if hosted:
        # Only bridge Secrets for the explicitly enabled hosted demo.
        load_streamlit_secrets(st.secrets)
        if hosted_demo_issues(dict(os.environ)):
            st.error("Hosted demo configuration is incomplete. Contact the demo owner.")
            return
        if not st.session_state.get("hosted_authenticated", False):
            st.title("Private RAG portfolio demo")
            code = st.text_input("Demo access code", type="password")
            if st.button("Unlock demo"):
                if valid_access_code(code, dict(os.environ)):
                    st.session_state["hosted_authenticated"] = True
                    st.rerun()
                else:
                    st.error("Invalid access code.")
            return

    st.title("Technical Documentation Search Assistant")
    if hosted:
        st.info(
            "Controlled demo: synthetic/non-sensitive documents only. "
            + ("One UTF-8 TXT/MD file (up to 24 KiB) and five questions per browser session. "
               if render_lite else "One file (up to 2 MiB) and five questions per browser session. ")
            + "Session limits are not global cost or security controls."
        )
    st.write(
        ("Upload a TXT or Markdown file and retrieve relevant excerpts "
         if render_lite else "Upload a PDF, TXT or Markdown file and retrieve relevant excerpts ")
        +
        "from that document. Offline extractive answers are the default; "
        "LLM answers are optional."
    )
    st.caption(
        ("FastEmbed ONNX and an in-memory, session-local vector index. "
         if render_lite else "Each processed upload has a separate Chroma collection. ")
        + "Only the current document is searched in this browser session."
    )

    st.divider()
    st.subheader("1. Upload Document")
    uploaded_file = st.file_uploader(
        ("Upload UTF-8 TXT or Markdown (up to 24 KiB; PDF supported in local version)"
         if render_lite else "Upload PDF, TXT, or Markdown file (up to 2 MiB for cloud demo)"
         if hosted else "Upload PDF, TXT, or Markdown file (up to 20 MB)"),
        type=["txt", "md"] if render_lite else ["pdf", "txt", "md"],
        max_upload_size=1 if render_lite else 2 if hosted else None,
    )
    if uploaded_file is not None and st.button("Process Document"):
        if hosted and not permitted_upload(
            uploaded_file.size, st.session_state.get("hosted_uploads_used", 0)
        ):
            st.warning(
                "The lightweight demo permits one document per session."
                if render_lite else "Hosted demo permits one document up to 2 MiB per session."
            )
            return
        if render_lite and uploaded_file.size > MAX_RENDER_UPLOAD_BYTES:
            st.warning("The lightweight demo accepts files up to 24 KiB.")
            return
        file_path = None
        try:
            with st.spinner("Indexing the document..." if render_lite else "Saving and indexing the document..."):
                if render_lite:
                    display_name, content = read_render_text(uploaded_file.name, uploaded_file.getvalue())
                    documents = [Document(page_content=content, metadata={"source": display_name})]
                else:
                    file_path = save_uploaded_file(uploaded_file)
                    documents = load_document(file_path, source_name=uploaded_file.name)
                    display_name = uploaded_file.name
                chunks = split_documents(documents)
                document_id = new_document_id()
                if render_lite:
                    st.session_state["render_index"] = RenderIndex(chunks, document_id=document_id)
                else:
                    create_vector_store(chunks, document_id=document_id)
        except (ValueError, OSError, RuntimeError) as exc:
            if render_lite and isinstance(exc, RuntimeError):
                st.error("Document indexing failed. Please try again later.")
            else:
                st.error(f"Document processing failed: {exc}")
        else:
            st.session_state["active_document_id"] = document_id
            st.session_state["document_name"] = display_name
            st.success(f"Document processed: {len(chunks)} indexed chunks.")
            if hosted:
                st.session_state["hosted_uploads_used"] = (
                    st.session_state.get("hosted_uploads_used", 0) + 1
                )
        finally:
            if hosted and file_path is not None:
                # Remove original upload; indexed chunks STILL persist in Chroma.
                try:
                    file_path.unlink(missing_ok=True)
                except OSError:
                    pass

    st.divider()
    st.subheader("2. Ask Questions")
    answer_mode = st.radio(
        "Answer mode",
        options=("Extractive (offline)", "Generative (LLM)", "Agent (LangGraph)"),
        index=0,
        help="Generative and Agent modes send questions and retrieved excerpts to the configured LLM endpoint; Agent mode also requests a document-scoped search tool.",
    )
    if answer_mode in {"Generative (LLM)", "Agent (LangGraph)"}:
        st.warning(
            "Privacy: Your question and retrieved document excerpts will be sent "
            "to the configured LLM endpoint. Use only documents you are "
            "authorized to share. For a local-only option, configure Ollama."
        )
    st.caption(
        f"Only excerpts with cosine similarity >= "
        f"{RENDER_MIN_RELEVANCE_SCORE if render_lite else MIN_RELEVANCE_SCORE:.2f} "
        "are shown. This heuristic threshold is not a confidence probability."
    )
    active_id = st.session_state.get("active_document_id")
    if active_id is None:
        st.info("Please upload and process a document first.")
        return

    if render_lite and "render_index" not in st.session_state:
        st.error("The current document index is unavailable. Start a new session.")
        return
    st.write(f"Current document: `{st.session_state['document_name']}`")
    question = st.text_input(
        "Ask a question about the current document",
        placeholder="Example: What does this project do?",
    )
    if st.button("Get Answer"):
        if hosted and not permitted_question(
            question, st.session_state.get("hosted_questions_used", 0)
        ):
            st.warning("Hosted demo permits five questions per session (max 400 characters each).")
            return
        if not question.strip():
            st.warning("Please enter a question.")
            return
        if hosted:
            # Count attempts before calling the external LLM, including failures.
            st.session_state["hosted_questions_used"] = (
                st.session_state.get("hosted_questions_used", 0) + 1
            )
        try:
            with st.spinner("Retrieving relevant excerpts..."):
                result = answer_question(
                    question,
                    retriever=st.session_state["render_index"].retrieve if render_lite else None,
                    document_id=active_id,
                    mode=(
                        "agent" if answer_mode == "Agent (LangGraph)"
                        else "generative" if answer_mode == "Generative (LLM)"
                        else "extractive"
                    ),
                )
        except (ValueError, RuntimeError) as exc:
            st.error(f"Search failed: {exc}")
            return
        st.subheader(
            "Grounded LLM Answer" if result["mode"] in {"generative", "agent"}
            else "Relevant Excerpts"
        )
        st.write(result["answer"])
        if result["mode"] in {"generative", "agent"}:
            st.caption(
                "Citations [1], [2], etc. refer to the numbered retrieved "
                "sources below. Citation checks are structural and do not "
                "guarantee factual accuracy."
            )
        if result["mode"] == "agent":
            if result.get("agent_tool_called"):
                st.caption("LangGraph tool used: search_current_document (once)")
                st.caption(f"Search query: {result.get('agent_search_query')}")
            else:
                st.caption("Agent did not call a tool; no document evidence was retrieved.")
            metrics = result.get("agent_metrics")
            if metrics:
                with st.expander("Agent execution metrics (no document content)"):
                    st.write(f"Outcome: {metrics['status']}")
                    st.write(f"Total: {metrics['total_ms']:.0f} ms")
                    st.write(
                        f"Planning: {metrics['planning_ms']:.0f} ms | "
                        f"Retrieval: {metrics['retrieval_ms']:.0f} ms | "
                        f"Generation: {metrics['generation_ms']:.0f} ms"
                    )
                    st.write(
                        f"Tool calls: {metrics['tool_calls']} | "
                        f"Retrieved chunks: {metrics['retrieved_chunks']}"
                    )
        st.subheader("Retrieved Sources")
        if not result["sources"]:
            st.info("No excerpts passed the relevance threshold.")
        for index, source in enumerate(result["sources"], start=1):
            page_label = (
                f" | PDF page {source['page'] + 1}"
                if isinstance(source.get("page"), int)
                else ""
            )
            relevance = source.get("relevance_score")
            score_label = (
                f" | Cosine similarity {relevance:.2f}"
                if isinstance(relevance, (int, float)) else ""
            )
            with st.expander(
                f"Source {index}: {source['source']} "
                f"| Chunk {source['chunk_id']}{page_label}{score_label}"
            ):
                st.write(source["preview"])


if __name__ == "__main__":
    main()
