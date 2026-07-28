import streamlit as st
import json
from groq import Groq

# Import your backend classes from your main python file (assuming your main file is named main.py)
# Make sure main.py is in the same directory!
from main import ToolRegistry, AgentState, LLMClient, AgentLoop, my_tools

# Page Config
st.set_page_config(page_title="Math Agent AI", page_icon="🧮", layout="centered")

st.title("🧮 AI Math Agent UI")
st.write("Ask any multi-step math question, and watch the agent reason and use tools in real-time!")

# Initialize API Key & Backend Components in Session State so they persist across reloads
if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent_state" not in st.session_state:
    # Initialize your agent state with the system prompt
    st.session_state.agent_state = AgentState(
        system_prompt="You are a precise mathematical assistant. Solve the user's problem step-by-step using your available math tools."
    )

if "llm_client" not in st.session_state:
    # Pulls your API key securely from Streamlit secrets vault
    API_KEY = st.secrets["GROQ_API_KEY"]
    st.session_state.llm_client = LLMClient(api_key=API_KEY)

if "agent_loop" not in st.session_state:
    st.session_state.agent_loop = AgentLoop(
        llm=st.session_state.llm_client, 
        tools=my_tools, 
        max_iterations=5
    )

# Display prior chat messages from Streamlit session state
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle User Chat Input
if prompt := st.chat_input("What would you like to calculate?"):
    # 1. Display user message in UI container
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Run Agent Loop & Display Assistant Response
    with st.chat_message("assistant"):
        with st.spinner("Thinking and calculating..."):
            try:
                # Execute your backend agent loop
                final_output = st.session_state.agent_loop.run(
                    goal=prompt, 
                    state=st.session_state.agent_state
                )
                
                # Show final text response
                st.markdown(final_output)
                
                # Save assistant response to UI message history
                st.session_state.messages.append({"role": "assistant", "content": final_output})
                
            except Exception as e:
                error_msg = f"An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
