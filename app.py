import os

import streamlit as st
from dotenv import load_dotenv

from utils.rag import RAG


# -------------------------------------------------------
# Initial Setup
# -------------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide",
)


# -------------------------------------------------------
# Session State
# -------------------------------------------------------

if "rag" not in st.session_state:
    st.session_state.rag = RAG()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None


# -------------------------------------------------------
# Sidebar
# -------------------------------------------------------

with st.sidebar:

    st.title("📄 PDF RAG")

    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
    )

    process_button = st.button(
        "🚀 Process PDF",
        use_container_width=True,
    )

    st.markdown("---")

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True,
    ):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")

    if st.session_state.pdf_processed:

        st.success("✅ PDF Ready")

        st.write(
            f"**Current PDF:**\n\n{st.session_state.current_pdf}"
        )

    else:

        st.warning("No PDF processed.")


# -------------------------------------------------------
# Process PDF
# -------------------------------------------------------

if process_button:

    if uploaded_file is None:

        st.error("Please upload a PDF first.")

    else:

        os.makedirs("data", exist_ok=True)

        pdf_path = os.path.join(
            "data",
            uploaded_file.name,
        )

        with open(pdf_path, "wb") as f:

            f.write(uploaded_file.getbuffer())

        with st.spinner("Processing PDF..."):

            st.session_state.rag.process_pdf(
                pdf_path
            )

        st.session_state.pdf_processed = True

        st.session_state.current_pdf = uploaded_file.name

        st.success("PDF processed successfully!")



# -------------------------------------------------------
# Main Page
# -------------------------------------------------------

st.title("📄 PDF RAG Chatbot")

st.caption(
    "Ask questions about your uploaded PDF."
)

st.markdown("---")


# -------------------------------------------------------
# Chat History
# -------------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and "pages" in message
            and message["pages"]
        ):

            st.caption(
                "📚 Source Pages: "
                + ", ".join(
                    map(str, message["pages"])
                )
            )


# -------------------------------------------------------
# Chat Input
# -------------------------------------------------------

if prompt := st.chat_input(
    "Ask a question..."
):

    if not st.session_state.pdf_processed:

        st.warning(
            "Please process a PDF first."
        )

        st.stop()

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):

        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            result = st.session_state.rag.ask(
                prompt
            )

            answer = result["answer"]

            pages = result["pages"]

            st.markdown(answer)

            if pages:

                st.caption(
                    "📚 Source Pages: "
                    + ", ".join(
                        map(str, pages)
                    )
                )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "pages": pages,
        }
    )