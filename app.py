import os
import shutil

import streamlit as st
from database_drop import Database_drop_function
import embedding
import pipeline
import Agents

from langchain_chroma import Chroma
import gc

# ============================================================
# PAGE CONFIG
# ============================================================
Database_drop_function()
st.set_page_config(
    page_title="RAG Research Assistant",
    page_icon="📚",
    layout="wide",
)


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_db_ready" not in st.session_state:
    st.session_state.vector_db_ready = False

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None


# ============================================================
# UI STYLE
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 800;
        letter-spacing: -1px;
    }

    .subtitle {
        color: #9ca3af;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .status-card {
        padding: 14px;
        border-radius: 12px;
        background: rgba(46, 160, 67, 0.10);
        border: 1px solid rgba(46, 160, 67, 0.25);
        margin-top: 10px;
        margin-bottom: 15px;
    }

    @media (max-width: 768px) {

        .main-title {
            font-size: 28px;
        }

        .subtitle {
            font-size: 14px;
        }

        .stButton button {
            width: 100%;
        }

    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "## 📚 RAG Research Assistant"
    )

    st.caption(
        "Upload a PDF and chat with your document."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
    )

    # ========================================================
    # AUTOMATIC PDF PROCESSING
    # ========================================================

    if uploaded_file is not None:

        st.write(
            f"📄 **{uploaded_file.name}**"
        )

        # Process only when a NEW PDF is uploaded
        if (
            st.session_state.pdf_name
            != uploaded_file.name
        ):

            try:

                with st.spinner(
                    "Creating ChromaDB from PDF..."
                ):

                    # ----------------------------------------
                    # 1. Delete old ChromaDB
                    # ----------------------------------------

                    

                    # if os.path.exists("chroma_DB"):

                    #     try:
                    #         # Delete Chroma collection first
                    #         if "vectorestore" in st.session_state:
                    #             st.session_state.vectorstore.delete_collection()
                    #             del st.session_state.vectorestore

                    #     except Exception as e:
                    #         print("Collection delete:", e)

                    #     # Release Python references
                    #     gc.collect()

                    #     # Now delete the complete folder
                    #     shutil.rmtree(
                    #         "chroma_DB",
                    #         ignore_errors=True
                    #     )


                    # ----------------------------------------
                    # 2. Create ChromaDB directory
                    # ----------------------------------------

                    os.makedirs(
                        "chroma_DB",
                        exist_ok=True,
                    )


                    # ----------------------------------------
                    # 3. Save uploaded PDF
                    # ----------------------------------------

                    os.makedirs(
                        "pdf_files",
                        exist_ok=True,
                    )

                    pdf_path = os.path.join(
                        "pdf_files",
                        uploaded_file.name,
                    )

                    with open(
                        pdf_path,
                        "wb",
                    ) as file:

                        file.write(
                            uploaded_file.getbuffer()
                        )


                    # ----------------------------------------
                    # 4. Run your existing embedding chain
                    #
                    # PDF
                    # ↓
                    # chunks
                    # ↓
                    # embeddings
                    # ↓
                    # ChromaDB
                    # ----------------------------------------

                    embedding.final_embedding.invoke(
                        pdf_path
                    )


                    # ----------------------------------------
                    # 5. Open the newly created ChromaDB
                    # ----------------------------------------

                    # vectorstore = Chroma(
                    #     collection_name="research_documents",
                    #     persist_directory="chroma_DB",
                    #     embedding_function=embedding.embeddings,
                    # )


                    # ----------------------------------------
                    # 6. Create retriever
                    # ----------------------------------------

                    # retriever = vectorstore.as_retriever(
                    #     search_type="similarity",
                    #     search_kwargs={
                    #         "k": 5
                    #     },
                    # )


                    # ----------------------------------------
                    # 7. VERY IMPORTANT
                    #
                    # Update Agents.question_embedding
                    # AND pipeline.question_embedding
                    #
                    # Because pipeline.py imported:
                    #
                    # from Agents import question_embedding
                    # ----------------------------------------

                    # Agents.question_embedding = retriever

                    # pipeline.question_embedding = retriever


                    # ----------------------------------------
                    # 8. Save state
                    # ----------------------------------------

                    st.session_state.vector_db_ready = True

                    st.session_state.pdf_name = (
                        uploaded_file.name
                    )

                    # New PDF = new conversation
                    st.session_state.messages = []


                st.success(
                    "✅ PDF uploaded and ChromaDB created!"
                )


            except Exception as e:

                st.session_state.vector_db_ready = False

                st.error(
                    f"Failed to create ChromaDB: {e}"
                )


    # ========================================================
    # STATUS
    # ========================================================

    st.divider()

    if st.session_state.vector_db_ready:

        st.markdown(
            f"""
            <div class="status-card">

            🟢 <b>Knowledge Base Ready</b>

            <br><br>

            📄 {st.session_state.pdf_name}

            <br>

            🗄️ ChromaDB Ready

            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        st.info(
            "Upload a PDF to create ChromaDB."
        )


    # ========================================================
    # CLEAR CHAT
    # ========================================================

    
    if st.button(
        "🧹 Clear Chat",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()
        

# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="main-title">RAG Research Assistant</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="subtitle">
    Upload a PDF and start chatting with your RAG-powered AI assistant.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# WELCOME
# ============================================================

if not st.session_state.messages:

    st.info(
        "👋 Upload a PDF from the sidebar to create your "
        "knowledge base and start chatting."
    )


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for item in st.session_state.messages:

    if item.startswith(
        "HumanMessaage:- "
    ):

        user_message = item.replace(
            "HumanMessaage:- ",
            "",
            1,
        )

        with st.chat_message("user"):

            st.markdown(
                user_message
            )


    elif item.startswith(
        "AI_Reply:- "
    ):

        ai_message = item.replace(
            "AI_Reply:- ",
            "",
            1,
        )

        with st.chat_message("assistant"):

            st.markdown(
                ai_message
            )


# ============================================================
# CHAT INPUT
# ============================================================

user_input = st.chat_input(
    "Ask something about your PDF..."
)


if user_input:

    # --------------------------------------------------------
    # Make sure ChromaDB exists
    # --------------------------------------------------------

    if not st.session_state.vector_db_ready:

        st.warning(
            "Please upload a PDF first."
        )

        st.stop()


    # --------------------------------------------------------
    # USER MESSAGE
    # --------------------------------------------------------

    with st.chat_message("user"):

        st.markdown(
            user_input
        )


    # --------------------------------------------------------
    # AI RESPONSE
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching your PDF and web..."
        ):

            try:

                # Your existing backend
                run_result = pipeline.run_research_pipeline(
                    st.session_state.messages,
                    user_input,
                )


                # Your pipeline appends:
                #
                # AI_Reply:- <answer>
                #
                # to message list.

                final_message = (
                    st.session_state.messages[-1]
                )


                final_answer = final_message.replace(
                    "AI_Reply:- ",
                    "",
                    1,
                )


                st.markdown(
                    final_answer
                )


            except Exception as e:

                st.error(
                    "Something went wrong while "
                    "processing your question."
                )

                st.exception(e)