#agents.py
"""The supervisor agent delegates to two specialised worker subagents.

Has 6 tools in total: 2 subagents, 1 search tool, and 3 action tools.
The subagents are specialised workers that the supervisor agent sees and calls as tools.
the search tool is a simple function that returns wanted and missing persons from the JCF registry.
the action tools are functions that a human officer approves before they are executed.

MemorySaver stores each conversation by thread_id. 
The supervisor agent sees the subagents as tools, but the subagents never see the supervisor's chat.
The MemorySaver allows HITL (Human In The Loop) to save a paused conversation and resume it later.

"""

#-------------------------------------------------------------- IMPORTS ------------------------------------------------------------------
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import MemorySaver

from config import SUBAGENT_MODEL, SUPERVISOR_MODEL
from middleware import build_supervisor_middleware
from subagents import create_subagents
from tools import ACTION_TOOLS, search_wanted_and_missing_registry

#-------------------------------------------------------------- PROMPT ------------------------------------------------------------------

SUPERVISOR_PROMPT = """You are the JCF Public Safety Assistant, the coordinator for the Jamaica Constabulary Force.
Delegate instead of answering from memory:
- Traffic fines, demerit points, section codes, fine totals -> traffic_fine_specialist
- Divisional crime statistics, rankings, murder counts -> crime_statistics_analyst
- Wanted persons, missing persons, tip-line numbers -> search_wanted_and_missing_registry
Actions (a human officer approves each one): issue_traffic_notice, notify_email, log_sighting_report.
Rules:
- The specialists cannot see this conversation, so give them complete questions.
- Never invent figures, names or section codes.
- [REDACTED_EMAIL] and [REDACTED_TRN] are personal data removed for privacy: never ask for them.
- There are no personal records. If a user asks about their own fines, say you cannot check an individual's 
record, then give the official fine for the offence they named.
- When delegating, send only the offence or statistic, never names or personal details.
- If a reviewer edits or rejects an action, accept it and explain the outcome."""

#-------------------------------------------------------------- SUPERVISOR AGENT ------------------------------------------------------------------
def build_agent():
    """Builds the supervisor agent to .invoke().
    Uses the supervisor and subagent model specified in the .env or the defaults in the config file.
    Every .invoke() must include config={"configurable": {"thread_id": "..."}}.
    
    Returns:
        The supervisor agent (LangGraph graph with its subagents, middleware and MemorySaver).
    """
    model = init_chat_model(SUPERVISOR_MODEL, temperature=0)
    subagent_model = init_chat_model(SUBAGENT_MODEL, temperature=0)

    tools = create_subagents(subagent_model) + [search_wanted_and_missing_registry] + ACTION_TOOLS
    return create_agent(
        model,
        tools=tools,
        system_prompt=SUPERVISOR_PROMPT,
        middleware=build_supervisor_middleware(),
        checkpointer=MemorySaver(),
    )