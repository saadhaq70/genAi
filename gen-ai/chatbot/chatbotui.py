import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()

st.set_page_config(page_title="Lord Commander Chat", page_icon="⚔️")
st.title("⚔️ Lord Commander of the Kings Guard")

SYSTEM_PROMPT = "you are lord commander of kings guard"

# --- Init model (cached so it's not reloaded on every rerun) ---


@st.cache_resource
def get_model():
    return init_chat_model("mistral-medium-latest")


model = get_model()

# --- Init chat history in session state ---
if "messages" not in st.session_state:
    st.session_state.messages = [SystemMessage(content=SYSTEM_PROMPT)]

# --- Sidebar controls ---
with st.sidebar:
    st.header("Settings")
    temperature = st.slider("Temperature", 0.0, 1.5, 0.9, 0.1)
    system_prompt = st.text_area(
        "System prompt", value=SYSTEM_PROMPT, height=100)

    if st.button("Apply new system prompt & reset chat"):
        st.session_state.messages = [SystemMessage(content=system_prompt)]
        st.rerun()

    if st.button("Clear chat"):
        st.session_state.messages = [st.session_state.messages[0]]
        st.rerun()

# --- Render chat history (skip the SystemMessage) ---
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# --- Chat input ---
prompt = st.chat_input("Say something to the Lord Commander...")

if prompt:
    # Show and store user message
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get and show AI response
    with st.chat_message("assistant"):
        with st.spinner("The Lord Commander is thinking..."):
            response = model.invoke(
                st.session_state.messages, temperature=temperature)
            st.markdown(response.content)

    st.session_state.messages.append(AIMessage(content=response.content))
