import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage
import time

# Initial configuration
st.set_page_config(page_title="Enhanced Chatbot", page_icon="🤖", layout="wide")
st.title("🤖 Enhanced Chatbot")
st.markdown("An enhanced chatbot built with LangChain + Streamlit")

# Sidebar configuration
with st.sidebar:
    st.header("Settings")

    # Temperature slider
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="Higher values = more creativity, Lower values = more consistency"
    )

    max_messages = st.number_input(
        "Max conversation length",
        min_value=2,
        max_value=50,
        value=20,
        help="Maximum number of messages to keep in history"
    )

    if st.button("🔄 Reset Conversation"):
        st.session_state.messages = []
        st.session_state.feedback = {}
        st.rerun()

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []
if "feedback" not in st.session_state:
    st.session_state.feedback = {}

try:
    chat_model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=temperature,
        streaming=True
    )

    for idx, msg in enumerate(st.session_state.messages):
        role = "assistant" if isinstance(msg, AIMessage) else "user"
        with st.chat_message(role):
            st.markdown(msg.content)

            if role == "assistant":
                cols = st.columns([0.1, 0.1, 1])
                with cols[0]:
                    if st.button("👍", key=f"like_{idx}"):
                        st.session_state.feedback[idx] = "liked"
                        st.toast("Thanks for your feedback!")
                with cols[1]:
                    if st.button("👎", key=f"dislike_{idx}"):
                        st.session_state.feedback[idx] = "disliked"
                        st.toast("Thanks for your feedback!")

    # Chat input with character counter
    max_chars = 1000
    question = st.chat_input(
        placeholder="Type your message...",
        max_chars=max_chars,
        key="chat_input"
    )

    if question:
        with st.chat_message("user"):
            st.markdown(question)

        st.session_state.messages.append(HumanMessage(content=question))

        if len(st.session_state.messages) > max_messages:
            st.session_state.messages = st.session_state.messages[-max_messages:]

        with st.chat_message("assistant"):
            with st.status("Thinking...", expanded=True) as status:
                response_placeholder = st.empty()
                full_response = ""

                try:
                    for chunk in chat_model.stream(st.session_state.messages):
                        full_response += chunk.content
                        response_placeholder.markdown(full_response + "▌")
                        time.sleep(0.01)

                    # Final response without cursor
                    response_placeholder.markdown(full_response)
                    status.update(label="Done!", state="complete")

                    # Add to history
                    st.session_state.messages.append(AIMessage(content=full_response))

                except Exception as e:
                    status.update(label="Error!", state="error")
                    st.error(f"An error occurred: {str(e)}")

except Exception as e:
    st.error(f"Failed to initialize the chatbot: {str(e)}")

st.sidebar.divider()
st.sidebar.markdown("### Conversation Stats")
total_messages = len(st.session_state.messages)
user_messages = len([m for m in st.session_state.messages if isinstance(m, HumanMessage)])
ai_messages = total_messages - user_messages
positive_feedback = len([f for f in st.session_state.feedback.values() if f == "liked"])

st.sidebar.markdown(f"""
- Total messages: {total_messages}
- User messages: {user_messages}
- AI messages: {ai_messages}
- Positive feedback: {positive_feedback}
""")