# 📄 Conversational RAG with PDF using LangChain + Groq + Streamlit

This project implements a **Conversational Retrieval-Augmented Generation (RAG)** system that allows users to **chat with PDF documents** using **LangChain**, **Groq LLMs**, and **Streamlit**, with support for:

* 📚 Multiple PDF uploads
* 💬 Multiple chat sessions (like ChatGPT)
* 🗑 Delete individual chats
* 🧠 Context-aware follow-up questions
* ⚡ Fast inference using Groq

---

## 🚀 Features

* Conversational Question Answering over PDFs
* Chat history–aware retrieval
* Multiple chats with delete functionality
* Clean ChatGPT-style UI
* Uses **Groq LLaMA-4** models for fast responses
* Modular & production-ready LangChain setup

---

## 🧠 Architecture Overview

```
PDFs
 ↓
Document Loader
 ↓
Text Splitter
 ↓
Embeddings (HuggingFace)
 ↓
Vector Store (Chroma)
 ↓
Retriever
 ↓
History-Aware Retriever
 ↓
LLM (Groq)
 ↓
Streamlit Chat UI
```

---

## 🛠 Environment Setup

### 1️⃣ Create Conda Environment (Python 3.10)

```bash
conda create -p venv python==3.10 -y
conda activate venv/

pip install -r requirements.txt
```

---

### 2️⃣ Clean Conflicting LangChain Packages (IMPORTANT)

```bash
pip uninstall -y \
langchain-groq \
langchain-huggingface \
langchain-chroma \
langgraph-prebuilt \
langchain-classic
```

> ✅ This prevents **import errors**, **version conflicts**, and **deprecated APIs**

---

### 3️⃣ Install Stable & Compatible Versions

```bash
pip install langchain==0.2.14 \
langchain-core==0.2.41 \
langchain-community==0.2.12 \
langchain-text-splitters==0.2.4

pip install langchain-groq==0.1.9
pip install langchain-huggingface==0.0.3
```

---

### 4️⃣ Install Remaining Dependencies

```bash
pip install streamlit python-dotenv chromadb pypdf sentence-transformers
```

---

## 🔐 Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

---

## 📦 Libraries Explained (In Detail)

### 🔹 Streamlit

```python
import streamlit as st
```

* Frontend framework for Python
* Used for UI, chat interface, sidebar, file uploads
* Provides `st.chat_message`, `st.chat_input` for ChatGPT-like UX

---

### 🔹 LangChain Core

```python
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
```

* Core orchestration layer
* Connects retriever → LLM → output
* `create_history_aware_retriever`: rewrites follow-up questions
* `create_retrieval_chain`: combines retriever + QA chain

---

### 🔹 LangChain Community

```python
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory
```

* Community-maintained integrations
* `Chroma`: vector database
* `PyPDFLoader`: reads PDF files
* `ChatMessageHistory`: stores chat memory

---

### 🔹 LangChain Core Utilities

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
```

* Prompt templates for structured LLM input
* Message placeholders for chat history
* `RunnableWithMessageHistory`: attaches memory to chain

---

### 🔹 Text Splitters

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
```

* Splits large PDF text into overlapping chunks
* Prevents context overflow
* Improves retrieval accuracy

---

### 🔹 HuggingFace Embeddings

```python
from langchain_huggingface import HuggingFaceEmbeddings
```

* Converts text → vectors
* Uses `all-MiniLM-L6-v2`
* Lightweight and fast for semantic search

---

### 🔹 Chroma Vector Store

```python
Chroma.from_documents(...)
```

* Stores embeddings locally in memory
* Enables similarity search
* Used as retriever backend

---

### 🔹 Groq LLM

```python
from langchain_groq import ChatGroq
```

* Ultra-fast inference engine
* Uses LLaMA-4 Maverick
* Ideal for RAG workloads

---

## 💬 Chat Management Logic

* Each chat stored in `st.session_state.store`
* Sidebar allows:

  * ➕ New Chat
  * 🗑 Delete Chat
  * 🔁 Switch between chats
* Chat history preserved per session

---

## 🧠 RAG Logic (Step-by-Step)

1. Upload PDFs
2. Load PDFs using `PyPDFLoader`
3. Split text into chunks
4. Create embeddings
5. Store in Chroma
6. Create retriever
7. Make retriever history-aware
8. Combine retriever + LLM
9. Attach chat memory
10. Answer user queries contextually

---

## ✅ Why This Project Is Strong

✔ Uses **latest stable LangChain architecture**
✔ Proper version control & dependency hygiene
✔ Clean RAG design
✔ Production-grade memory handling
✔ Interview-ready explanation

---
