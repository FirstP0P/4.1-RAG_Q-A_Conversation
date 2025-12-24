import os
import streamlit as st
from dotenv import load_dotenv

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# --------------------------------------------------
# ENV
# --------------------------------------------------
load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

# --------------------------------------------------
# STREAMLIT CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Conversational RAG with PDFs",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Conversational RAG with PDF")
st.caption("Chat with your documents — multiple chats supported")

# --------------------------------------------------
# EMBEDDINGS
# --------------------------------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------
if "store" not in st.session_state:
    st.session_state.store = {}

if "active_session" not in st.session_state:
    st.session_state.active_session = "Chat 1"

if st.session_state.active_session not in st.session_state.store:
    st.session_state.store[st.session_state.active_session] = ChatMessageHistory()

# --------------------------------------------------
# GLOBAL SESSION HISTORY FUNCTION  ✅ FIX
# --------------------------------------------------
def get_session_history(session: str) -> BaseChatMessageHistory:
    if session not in st.session_state.store:
        st.session_state.store[session] = ChatMessageHistory()
    return st.session_state.store[session]

# --------------------------------------------------
# SIDEBAR — CHAT MANAGEMENT
# --------------------------------------------------
with st.sidebar:
    st.header("💬 Chats")

    if st.button("➕ New Chat"):
        new_chat_id = f"Chat {len(st.session_state.store) + 1}"
        st.session_state.store[new_chat_id] = ChatMessageHistory()
        st.session_state.active_session = new_chat_id
        st.rerun()

    st.markdown("---")

    for chat_id in list(st.session_state.store.keys()):
        col1, col2 = st.columns([4, 1])

        with col1:
            if st.button(chat_id, key=f"select_{chat_id}"):
                st.session_state.active_session = chat_id
                st.rerun()

        with col2:
            if st.button("🗑", key=f"delete_{chat_id}"):
                del st.session_state.store[chat_id]

                if st.session_state.store:
                    st.session_state.active_session = next(iter(st.session_state.store))
                else:
                    st.session_state.active_session = "Chat 1"
                    st.session_state.store["Chat 1"] = ChatMessageHistory()

                st.rerun()

    st.markdown("---")

    uploaded_files = st.file_uploader(
        "📤 Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
    )

# --------------------------------------------------
# GROQ LLM
# --------------------------------------------------
if not os.getenv("GROQ_API_KEY"):
    st.error("❌ GROQ_API_KEY not found in .env")
    st.stop()

llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
)

# --------------------------------------------------
# RAG PIPELINE (ONLY AFTER PDF UPLOAD)
# --------------------------------------------------
rag_chain = None

if uploaded_files:
    documents = []

    for uploaded_file in uploaded_files:
        temp_path = f"./temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getvalue())

        loader = PyPDFLoader(temp_path)
        documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=5000,
        chunk_overlap=500,
    )

    splits = splitter.split_documents(documents)

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
    )

    retriever = vectorstore.as_retriever()

    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Rewrite the question so it is standalone."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             "Use the context to answer the question concisely.\n\n{context}"),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )

    qa_chain = create_stuff_documents_chain(llm, qa_prompt)

    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        qa_chain,
    )

    rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

# --------------------------------------------------
# CHAT UI
# --------------------------------------------------
session_id = st.session_state.active_session
session_history = get_session_history(session_id)

for msg in session_history.messages:
    if msg.type == "human":
        st.chat_message("user").write(msg.content)
    else:
        st.chat_message("assistant").write(msg.content)

user_input = st.chat_input("Ask a question about your PDFs...")

if user_input:
    if not uploaded_files:
        st.warning("📄 Please upload a PDF first")
    else:
        with st.chat_message("user"):
            st.write(user_input)

        response = rag_chain.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": session_id}},
        )

        with st.chat_message("assistant"):
            st.write(response["answer"])
