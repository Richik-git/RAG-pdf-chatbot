import os
import streamlit as st
from dotenv import load_dotenv

from utils.rag import RAG


load_dotenv()

st.set_page_config(
    page_title="Document Research Assistant",
    layout="wide"
)


if "rag" not in st.session_state:
    st.session_state.rag = RAG()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "documents" not in st.session_state:
    st.session_state.documents = []


rag = st.session_state.rag


st.markdown(
    """
    <style>
    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .source-card {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 10px;
        padding: 14px;
        margin-top: 8px;
    }

    .source-title {
        font-weight: 600;
        margin-bottom: 6px;
    }

    .source-text {
        color: rgba(128,128,128,0.95);
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)


with st.sidebar:

    st.title("Document Research")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    process = st.button(
        "Process documents",
        use_container_width=True
    )

    if process:

        if not uploaded_files:

            st.error(
                "Upload at least one PDF."
            )

        else:

            os.makedirs(
                "data",
                exist_ok=True
            )

            paths = []

            for uploaded_file in uploaded_files:

                safe_name = os.path.basename(
                    uploaded_file.name
                )

                path = os.path.join(
                    "data",
                    safe_name
                )

                with open(
                    path,
                    "wb"
                ) as file:
                    file.write(
                        uploaded_file.getbuffer()
                    )

                paths.append(path)

            with st.spinner(
                "Processing documents..."
            ):

                rag.process_pdfs(paths)

            st.session_state.documents = (
                rag.get_document_names()
            )

            st.session_state.messages = []

            st.success(
                f"{len(paths)} document(s) processed."
            )

    st.divider()

    available_documents = (
        rag.get_document_names()
        if rag.ready
        else []
    )

    selected_documents = st.multiselect(
        "Search documents",
        available_documents,
        default=available_documents
    )

    st.divider()

    if st.button(
        "Clear conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


st.title("Document Research Assistant")

st.caption(
    "Ask questions across your uploaded PDF documents."
)


if not rag.ready:

    st.info(
        "Upload PDF documents from the sidebar and process them to begin."
    )


for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            st.markdown(
                "#### Sources"
            )

            for source in message["sources"]:

                score = source.get(
                    "score"
                )

                score_text = ""

                if score is not None:
                    score_text = (
                        f" · relevance {score:.3f}"
                    )

                st.markdown(
                    f"""
                    <div class="source-card">
                        <div class="source-title">
                            {source["document"]} · Page {source["page"]}{score_text}
                        </div>
                        <div class="source-text">
                            {source["content"][:500]}...
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


if prompt := st.chat_input(
    "Ask a question about your documents..."
):

    if not rag.ready:

        st.warning(
            "Process at least one document first."
        )

        st.stop()

    history = st.session_state.messages.copy()

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents..."
        ):

            result = rag.ask(
                question=prompt,
                history=history,
                selected_documents=selected_documents
            )

        answer_placeholder = st.empty()

        answer = ""

        for token in rag.stream_answer(
            prompt,
            result["documents"]
        ):

            answer += token

            answer_placeholder.markdown(
                answer
            )

        sources = result["sources"]

        if sources:

            st.markdown(
                "#### Sources"
            )

            for source in sources:

                score = source.get(
                    "score"
                )

                score_text = ""

                if score is not None:
                    score_text = (
                        f" · relevance {score:.3f}"
                    )

                st.markdown(
                    f"""
                    <div class="source-card">
                        <div class="source-title">
                            {source["document"]} · Page {source["page"]}{score_text}
                        </div>
                        <div class="source-text">
                            {source["content"][:500]}...
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })