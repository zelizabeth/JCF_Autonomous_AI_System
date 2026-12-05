
import streamlit as st
import uuid
import json

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.types import Command

from agent import build_agent
from middleware import EVENTS

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="JCF Public Safety Assistant",
    page_icon="🛡️",
    layout="wide"
)

# Interface styling
st.markdown("""
<style>
.stMarkdown, .stCaption, pre, code {
    overflow-wrap: anywhere;
    white-space: pre-wrap;
}
table {
    width: 100%;
    table-layout: fixed;
}
td, th {
    overflow-wrap: anywhere;
}
.jcf-header {
    background: #0b2e59;
    color: white;
    padding: 20px;
    border-radius: 10px;
    margin-bottom: 20px;
}
.jcf-header h2 {
    color: white;
    margin: 0;
}
</style>

<div class="jcf-header">
    <h2>JCF Public Safety Assistant</h2>
    Jamaica Constabulary Force | AI-Powered Information System
</div>
""", unsafe_allow_html=True)

# Initialize the agent
@st.cache_resource
def get_agent():
    return build_agent()

try:
    agent = get_agent()
except Exception as exc:
    st.error(f"Agent initialization failed: {exc}")
    st.stop()

# Conversation state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex[:12]
    st.session_state.pending = None

config = {
    "configurable": {
        "thread_id": st.session_state.thread_id
    }
}

# Run the agent
def run_agent(payload):
    with st.spinner("Agent working..."):
        try:
            result = agent.invoke(payload, config)

            interrupts = result.get("__interrupt__", [])

            st.session_state.pending = (
                interrupts[0].value if interrupts else None
            )

            if interrupts:
                EVENTS[st.session_state.thread_id].append({
                    "kind": "hitl",
                    "agent": "supervisor",
                    "detail": "Action awaiting human review"
                })

            return True

        except Exception as exc:
            st.error(f"Agent error: {exc}")
            return False

# Retrieve conversation history
def get_messages():
    state = agent.get_state(config)
    return state.values.get("messages", [])

# Sidebar
with st.sidebar:
    st.title("JCF Dashboard")

    st.caption(
        f"Thread ID: {st.session_state.thread_id}"
    )

    if st.button("New Conversation", use_container_width=True,
                 disabled=bool(st.session_state.pending)):
        st.session_state.thread_id = uuid.uuid4().hex[:12]
        st.session_state.pending = None
        st.rerun()

    st.divider()

    with st.expander("How to use"):
        st.write("""
        Enter a question about traffic fines, crime
        statistics, wanted or missing persons.

        Review proposed actions before approving,
        editing or rejecting them.

        Start a new conversation when needed.
        """)

    st.subheader("Sample Questions")

    samples = [
        "What is the fine for driving without a licence?",
        "Which division had the highest crime reduction?",
        "What was the national murder count in 2024?"
    ]

    for i, sample in enumerate(samples):
        if st.button(
            sample,
            key=f"sample_{i}",
            use_container_width=True,
            disabled=bool(st.session_state.pending)
        ):
            st.session_state.queued = sample

# Main dashboard layout
chat_col, review_col = st.columns([2, 1])

messages = get_messages()

# Chat interface
with chat_col:

    st.subheader("Conversation")

    if not messages:
        st.info(
            "Welcome! Ask a question to get started."
        )

    for i, message in enumerate(messages):

        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                if "[REDACTED_" in str(message.content):
                    st.badge("PII Redacted", color="orange")
                st.markdown(str(message.content))

        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):

                if message.content:
                    st.markdown(str(message.content))

                if message.tool_calls:
                    with st.expander("Agent Reasoning Steps"):
                        for tool in message.tool_calls:

                            if tool["name"] in ("traffic_fine_specialist", "crime_statistics_analyst"):
                                st.badge(
                                    "Subagent Delegation",
                                    color="blue"
                                )

                            st.write(tool["name"])
                            st.json(tool["args"])

        elif isinstance(message, ToolMessage):
            with st.expander(
                f"Tool Result: {message.name}"
            ):
                if message.status == "error":
                    st.badge("Tool Error", color="red")
                else:
                    st.badge("Completed", color="green")

                st.markdown(str(message.content))

    if st.session_state.pending:
        st.warning(
            "Execution paused. Human review is required."
        )

    prompt = st.chat_input(
        "Ask the JCF Public Safety Assistant...",
        disabled=bool(st.session_state.pending)
    )

    prompt = prompt or st.session_state.pop("queued", None)

    if prompt and not st.session_state.pending:
        if run_agent({
            "messages": [HumanMessage(content=prompt)]
        }):
            st.rerun()

# Human-in-the-Loop panel
with review_col:

    st.subheader("Human Review (HITL)")

    pending = st.session_state.pending

    if not pending:
        st.success("No actions awaiting approval.")

    else:
        st.warning("Action requires human approval.")

        review_configs = {
            item["action_name"]: item
            for item in pending["review_configs"]
        }

        decisions = []
        valid = True

        for i, action in enumerate(
            pending["action_requests"]
        ):
            st.markdown(f"**{action['name']}**")
            st.json(action["args"])

            allowed = review_configs[
                action["name"]
            ]["allowed_decisions"]

            choice = st.radio(
                "Select decision",
                allowed,
                key=f"decision_{i}",
                index=None
            )

            if choice == "approve":
                decisions.append({"type": "approve"})

            elif choice == "reject":
                reason = st.text_area(
                    "Reason for rejection",
                    key=f"reject_{i}"
                )

                decisions.append({
                    "type": "reject",
                    "message": reason
                })

            elif choice == "edit":
                edited = st.text_area(
                    "Edit action arguments",
                    json.dumps(action["args"], indent=2),
                    key=f"edit_{i}"
                )

                try:
                    args = json.loads(edited)

                    if not isinstance(args, dict):
                        raise ValueError("Expected a JSON object")

                    decisions.append({
                        "type": "edit",
                        "edited_action": {
                            "name": action["name"],
                            "args": args
                        }
                    })

                except ValueError:
                    st.error("Invalid JSON arguments.")
                    valid = False

            elif choice == "respond":
                response = st.text_area(
                    "Enter response",
                    key=f"respond_{i}"
                )

                decisions.append({
                    "type": "respond",
                    "message": response
                })

            else:
                valid = False

            st.divider()

        if st.button(
            "Submit Decisions",
            type="primary",
            disabled=not valid
        ):
            if run_agent(
                Command(resume={"decisions": decisions})
            ):
                st.rerun()

    # System telemetry
    st.divider()
    st.subheader("System Telemetry")

    events = EVENTS.get(
        st.session_state.thread_id, []
    )

    if not events:
        st.caption("No recorded events yet.")

    colours = {"tool_error": "red", "delegation": "blue", "hitl": "orange"}
    for event in [e for e in events if e["kind"] != "source"][-10:]:
        st.badge(event["kind"], color=colours.get(event["kind"], "gray"))
        st.caption(
            f"{event['agent']}: {event['detail']}"
        )

    # Source citations
    st.divider()
    st.subheader("Cited Sources")

    sources = set()

    for message in messages:
        if isinstance(message, (AIMessage, ToolMessage)):
            for line in str(message.content).split("\n"):
                if line.startswith("[Source: "):
                    sources.add(line[len("[Source: "):].rstrip("]"))

    for event in events:
        if event["kind"] == "source":
            sources.add(event["detail"])

    if sources:
        for source in sorted(sources):
            st.write(source)
    else:
        st.caption("No sources cited yet.")
