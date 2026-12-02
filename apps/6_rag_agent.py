
import os
import uuid
import tempfile

from dotenv import load_dotenv
load_dotenv()

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_voyageai import VoyageAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import InMemoryVectorStore
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# CUSTOM CSS
# ==================================================


st.markdown("""
<style>

/* Main background */
.stApp {
    background: #F5F7FB;
    color: #1F2937;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #172033 !important;
}

[data-testid="stSidebar"] > div {
    background: #172033 !important;
}

/* Sidebar text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] div {
    color: #F1F5F9;
}

/* Sidebar title */
.sidebar-title {
    font-size: 23px;
    font-weight: 800;
    padding: 12px 5px 24px;
    color: #FFFFFF !important;
}

.sidebar-title span {
    background: linear-gradient(90deg, #8B9CFF, #D3A7FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Sidebar buttons */
[data-testid="stSidebar"] button {
    background: #293650 !important;
    color: #FFFFFF !important;
    border: 1px solid #43516D !important;
    border-radius: 10px !important;
}

[data-testid="stSidebar"] button p {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] button:hover {
    background: #3B4C70 !important;
    border-color: #91A5FF !important;
}

/* Uploaded PDF card */
.file-card {
    background: #293650;
    border: 1px solid #43516D;
    padding: 13px;
    border-radius: 12px;
    margin: 9px 0;
    color: #FFFFFF !important;
    font-size: 13px;
    word-break: break-word;
}

/* Main area */
.main .block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

/* Main heading */
.main-title {
    font-size: 36px;
    font-weight: 800;
    text-align: center;
    margin-top: 35px;
    color: #3347B0 !important;
}

.subtitle {
    text-align: center;
    color: #64748B !important;
    font-size: 15px;
    margin-top: 8px;
    margin-bottom: 35px;
}

/* Chat messages - white background and dark text */
[data-testid="stChatMessage"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    margin-bottom: 15px;
}

/* Chat message content */
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3,
[data-testid="stChatMessage"] span {
    color: #1E293B !important;
}

/* Chat input container */
[data-testid="stChatInput"] {
    background: #FFFFFF !important;
    border: 2px solid #CBD5E1 !important;
    border-radius: 16px !important;
    box-shadow: 0 5px 20px rgba(15, 23, 42, 0.07);
}

/* Input text */
[data-testid="stChatInput"] textarea {
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    background: #FFFFFF !important;
    caret-color: #3347B0 !important;
}

/* Input placeholder */
[data-testid="stChatInput"] textarea::placeholder {
    color: #64748B !important;
    -webkit-text-fill-color: #64748B !important;
    opacity: 1 !important;
}

/* Input focus */
[data-testid="stChatInput"]:focus-within {
    border-color: #536DFE !important;
    box-shadow: 0 0 0 3px rgba(83, 109, 254, 0.12);
}

/* Chat send button */
[data-testid="stChatInput"] button {
    color: #3347B0 !important;
}

/* General input fields */
.stTextInput input,
.stTextArea textarea {
    background: #FFFFFF !important;
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    border: 1px solid #CBD5E1 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 1px dashed #94A3B8 !important;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stFileUploader"] * {
    color: #1E293B !important;
}

/* Main buttons */
.stButton > button {
    background: #465DE8 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600;
}

.stButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background: #3347B0 !important;
}

/* Alert messages */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Spinner text */
[data-testid="stSpinner"] p {
    color: #334155 !important;
}

/* Code blocks */
[data-testid="stChatMessage"] pre {
    background: #F1F5F9 !important;
    color: #1E293B !important;
}

/* Links */
[data-testid="stChatMessage"] a {
    color: #3347B0 !important;
}

/* Mobile */
@media (max-width: 768px) {
    .main-title {
        font-size: 27px;
        margin-top: 20px;
    }

    .main .block-container {
        padding: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "agent": None,
    "vector_store": None,
    "document_uploaded": False,
    "uploaded_file_names": [],
    "chats": {},
    "current_chat_id": None,
    "memory": InMemorySaver()
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# CREATE NEW CHAT
# ==================================================

def create_new_chat():

    chat_id = str(uuid.uuid4())

    st.session_state.chats[chat_id] = {
        "title": "New Chat",
        "messages": []
    }

    st.session_state.current_chat_id = chat_id


if st.session_state.current_chat_id is None:
    create_new_chat()


# ==================================================
# DOCUMENT PROCESSING
# ==================================================

def process_document(uploaded_files):

    all_docs = []

    # Load multiple uploaded PDFs
    for uploaded_file in uploaded_files:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        try:

            loader = PyPDFLoader(temp_path)

            docs = loader.load()

            for doc in docs:

                doc.metadata["source"] = uploaded_file.name

            all_docs.extend(docs)

        finally:

            if os.path.exists(temp_path):
                os.remove(temp_path)

    if not all_docs:

        raise ValueError(
            "No readable content found in uploaded PDFs."
        )

    # Text Splitting
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(all_docs)

    # Embeddings
    embeddings = VoyageAIEmbeddings(
        model="voyage-4-lite"
    )

    # Vector Database
    vector_db = InMemoryVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    st.session_state.vector_store = vector_db

    # LLM
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0
    )

    # Retrieval Tool
    @tool
    def retrieve_context(query: str):
        """Retrieve relevant information from uploaded PDF documents."""

        docs = vector_db.similarity_search(
            query=query,
            k=5
        )

        context = ""

        for doc in docs:

            source = doc.metadata.get(
                "source",
                "Unknown"
            )

            page = doc.metadata.get(
                "page",
                0
            ) + 1

            context += (
                f"\nSource: {source}, Page: {page}\n"
                f"{doc.page_content}\n\n"
            )

        return (
            context
            if context
            else "No relevant information found."
        )

    # System Prompt
    system_prompt = """
    You are DocuMind AI, an intelligent PDF assistant.

    Answer questions using the uploaded PDF documents.

    Instructions:

    1. Always use retrieve_context for questions about uploaded documents.
    2. Answer only using retrieved document information.
    3. Never invent facts or information.
    4. If information is unavailable, clearly say it is not mentioned.
    5. Search across all uploaded PDF documents.
    6. Mention the source PDF and page number whenever possible.
    7. Answer in the same language as the user.
    8. Answer all parts of a multi-part question.
    """

    # Agent Memory
    agent = create_agent(
        model=llm,
        tools=[retrieve_context],
        system_prompt=system_prompt,
        checkpointer=st.session_state.memory
    )

    st.session_state.agent = agent

    st.session_state.document_uploaded = True

    st.session_state.uploaded_file_names = [
        file.name for file in uploaded_files
    ]


# ==================================================
# SIDEBAR UI
# ==================================================

with st.sidebar:

    # Branding
    st.markdown("""
    <div class="sidebar-title">
        ✦ <span>DocuMind AI</span>
        <div class="sidebar-subtitle">
            Intelligent PDF Assistant
        </div>
    </div>
    """, unsafe_allow_html=True)

    # New Chat
    if st.button(
        "＋  New Chat",
        use_container_width=True
    ):

        create_new_chat()
        st.rerun()

    st.divider()

    # Uploaded Documents
    st.markdown("### 📁 Uploaded Documents")

    if st.session_state.document_uploaded:

        for file_name in st.session_state.uploaded_file_names:

            st.markdown(
                f"""
                <div class="file-card">
                    📄 {file_name}
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown(
            '<p class="status-text">● Documents ready</p>',
            unsafe_allow_html=True
        )

    else:

        st.caption("No PDF uploaded yet.")

    st.divider()

    # Upload Section
    st.markdown("### ⬆️ Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if st.button(
        "Process Documents",
        use_container_width=True,
        disabled=not uploaded_files
    ):

        try:

            with st.spinner(
                "Reading and processing your PDFs..."
            ):

                process_document(uploaded_files)

            # Reset chat history after replacing documents
            st.session_state.chats = {}

            create_new_chat()

            st.success(
                "Documents processed successfully!"
            )

            st.rerun()

        except Exception as error:

            st.error(
                f"Processing failed: {error}"
            )

    st.divider()

    # Chat History
    st.markdown("### 💬 Recent Chats")

    for chat_id, chat in reversed(
        list(st.session_state.chats.items())
    ):

        is_active = (
            chat_id == st.session_state.current_chat_id
        )

        button_label = (
            f"● {chat['title']}"
            if is_active
            else chat["title"]
        )

        if st.button(
            button_label,
            key=f"chat_{chat_id}",
            use_container_width=True
        ):

            st.session_state.current_chat_id = chat_id

            st.rerun()

    st.divider()

    st.markdown("""
    <div style="
        font-size:11px;
        color:#929bbd;
        text-align:center;
        padding:10px;
    ">
        Powered by LangChain • LangGraph • Groq
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# MAIN CHAT UI
# ==================================================

current_chat = st.session_state.chats[
    st.session_state.current_chat_id
]


# --------------------------------------------------
# EMPTY STATE
# --------------------------------------------------

if not st.session_state.document_uploaded:

    st.markdown("""
    <div class="main-title">
        Welcome to DocuMind AI ✨
    </div>

    <div class="subtitle">
        Upload your documents and start an intelligent conversation.
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Please upload and process a PDF from the left sidebar."
    )


# --------------------------------------------------
# CHAT SCREEN
# --------------------------------------------------

else:

    st.markdown("""
    <div class="main-title">
        Chat with your Documents ✨
    </div>

    <div class="subtitle">
        Ask anything and get intelligent answers from your PDFs.
    </div>
    """, unsafe_allow_html=True)

    # Display Previous Messages
    for message in current_chat["messages"]:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # Chat Input
    query = st.chat_input(
        "Ask anything about your documents..."
    )

    if query:

        # Generate Chat Title
        if current_chat["title"] == "New Chat":

            current_chat["title"] = query[:35]

        # Save User Message
        current_chat["messages"].append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):

            st.markdown(query)

        # --------------------------------------------------
        # AI RESPONSE WITH LOADER + STREAMING
        # --------------------------------------------------

        with st.chat_message("assistant"):

            response_placeholder = st.empty()

            full_response = ""

            try:

                # Show loader during agent processing
                with st.spinner(
                    "DocuMind AI is searching your documents..."
                ):

                    stream = st.session_state.agent.stream(
                        {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": query
                                }
                            ]
                        },
                        {
                            "configurable": {
                                "thread_id": st.session_state.current_chat_id
                            }
                        },
                        stream_mode="messages"
                    )

                    # Process streaming chunks
                    for message_chunk, metadata in stream:

                        if (
                            metadata.get("langgraph_node") == "model"
                            and getattr(
                                message_chunk,
                                "content",
                                None
                            )
                        ):

                            chunk_content = message_chunk.content

                            # Normal text response
                            if isinstance(chunk_content, str):

                                full_response += chunk_content

                                response_placeholder.markdown(
                                    full_response + "▌"
                                )

                            # List-based response content
                            elif isinstance(chunk_content, list):

                                for item in chunk_content:

                                    if (
                                        isinstance(item, dict)
                                        and item.get("type") == "text"
                                    ):

                                        full_response += item.get(
                                            "text",
                                            ""
                                        )

                                        response_placeholder.markdown(
                                            full_response + "▌"
                                        )

                # Final Response
                if not full_response:

                    full_response = (
                        "No response generated. Please try again."
                    )

                response_placeholder.markdown(
                    full_response
                )

            except Exception as error:

                full_response = (
                    f"Something went wrong: {str(error)}"
                )

                response_placeholder.error(
                    full_response
                )

            # Save Assistant Message
            current_chat["messages"].append({
                "role": "assistant",
                "content": full_response
            })
