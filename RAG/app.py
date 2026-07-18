"""
PDF Chat Assistant — Streamlit UI with conversational memory
Run with: streamlit run pdf_chat_app.py
"""

import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF Chat Assistant",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom styling (dark, modern)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        :root {
            --bg: #0e1117;
            --card: #161b22;
            --accent: #6366f1;
            --accent-soft: rgba(99,102,241,0.15);
            --text-muted: #9ba3af;
        }

        .stApp {
            background: radial-gradient(circle at top left, #131722 0%, #0b0d12 60%);
        }

        section[data-testid="stSidebar"] {
            background: #0b0d12;
            border-right: 1px solid #1f2430;
        }

        h1, h2, h3 {
            font-family: 'Segoe UI', sans-serif;
            letter-spacing: -0.02em;
        }

        .app-header {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            padding: 0.5rem 0 1.2rem 0;
        }

        .app-header .badge {
            background: linear-gradient(135deg, #6366f1, #8b5cf6);
            color: white;
            font-size: 0.7rem;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-weight: 600;
        }

        .stChatMessage {
            background: var(--card) !important;
            border: 1px solid #1f2430;
            border-radius: 14px !important;
            padding: 0.6rem 0.9rem !important;
        }

        [data-testid="stChatMessageContent"] p {
            color: #e5e7eb;
        }

        .stChatInputContainer, [data-testid="stChatInput"] {
            border-radius: 14px !important;
        }

        div[data-testid="stExpander"] {
            border: 1px solid #1f2430;
            border-radius: 10px;
            background: #10141c;
        }

        .stButton>button {
            background: var(--accent-soft);
            color: #c7d2fe;
            border: 1px solid var(--accent);
            border-radius: 10px;
            font-weight: 500;
        }
        .stButton>button:hover {
            background: var(--accent);
            color: white;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Cached resources (loaded once per session)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading knowledge base…")
def load_pipeline():
    embedding_model = MistralAIEmbeddings(model="mistral-embed")

    vector_store = Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding_model,
    )

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
    )

    llm = ChatMistralAI(model="mistral-small-2506")
    return retriever, llm


retriever, llm = load_pipeline()

# The prompt now includes a MessagesPlaceholder so prior turns (as proper
# human/ai role messages) are fed back into the model — this is the "memory".
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful AI assistant. Use ONLY the provided context "
            "to answer the question. If the answer is not present in the "
            'context, say: "I could not find the answer in the document." '
            "You may also use the prior conversation to understand follow-up "
            "questions, but never invent facts that aren't in the context.",
        ),
        MessagesPlaceholder("chat_history"),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []          # for rendering the chat UI
if "chat_history" not in st.session_state:
    # HumanMessage/AIMessage objects fed to the LLM
    st.session_state.chat_history = []
if "last_sources" not in st.session_state:
    st.session_state.last_sources = {}

MAX_TURNS_REMEMBERED = 6  # keep the last N exchanges to control token usage

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📄 PDF Chat Assistant")
    st.caption("Ask questions grounded in your document. Answers are restricted "
               "to what's actually in the PDF.")
    st.divider()
    st.markdown(f"**Turns remembered:** last {MAX_TURNS_REMEMBERED}")
    st.markdown(
        f"**Messages in this session:** {len(st.session_state.messages)}")

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.session_state.last_sources = {}
        st.rerun()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <h2 style="margin:0;">💬 Chat with your PDF</h2>
        <span class="badge">Mistral · RAG</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.info(
        "Ask anything about the document below. I'll only answer from what's inside it.")

# ---------------------------------------------------------------------------
# Render history
# ---------------------------------------------------------------------------
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and i in st.session_state.last_sources:
            with st.expander("📎 Sources used"):
                for j, chunk in enumerate(st.session_state.last_sources[i], start=1):
                    st.markdown(f"**Chunk {j}**")
                    st.caption(chunk[:400] + ("…" if len(chunk) > 400 else ""))

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
query = st.chat_input("Ask something about the document…")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(query)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking…"):
            docs = retriever.invoke(query)
            context = "\n\n".join(doc.page_content for doc in docs)

            final_prompt = prompt.invoke(
                {
                    "context": context,
                    "question": query,
                    "chat_history": st.session_state.chat_history,
                }
            )
            response = llm.invoke(final_prompt)

        st.markdown(response.content)
        with st.expander("📎 Sources used"):
            for j, doc in enumerate(docs, start=1):
                st.markdown(f"**Chunk {j}**")
                st.caption(
                    doc.page_content[:400] + ("…" if len(doc.page_content) > 400 else ""))

    # Store assistant turn + sources for re-render
    assistant_index = len(st.session_state.messages)
    st.session_state.messages.append(
        {"role": "assistant", "content": response.content})
    st.session_state.last_sources[assistant_index] = [
        d.page_content for d in docs]

    # Update role-based memory (human/ai messages), trimmed to last N turns
    st.session_state.chat_history.append(HumanMessage(content=query))
    st.session_state.chat_history.append(AIMessage(content=response.content))
    st.session_state.chat_history = st.session_state.chat_history[-(
        MAX_TURNS_REMEMBERED * 2):]
