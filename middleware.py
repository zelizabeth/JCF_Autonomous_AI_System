#middleware.py
"""
Middleware that uses prebuild PII redaction, tool call limits, human-in-the-loop pausing, model retrying, and tool error handling from LangChain.
This helps the supervisor agent delegate to its subagents and action tools, while keeping the conversation safe and under control.
"""

#-------------------------------------------------------------- IMPORTS ------------------------------------------------------------------
from collections import defaultdict
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware, 
    ModelRetryMiddleware,
    PIIMiddleware, 
    ToolCallLimitMiddleware, 
    ToolErrorMiddleware
)
from langgraph.config import get_config

# thread_id -> list of events. 
EVENTS = defaultdict(list)

#-------------------------------------------------------------- MIDDLEWARE ------------------------------------------------------------------
def record(kind: str, agent: str, detail: str) -> None:
    """Save one event for the UI, under the conversation that is running now."""
    try:
        thread_id = get_config()["configurable"]["thread_id"]
    except (RuntimeError, KeyError):
        thread_id = "default"
    EVENTS[thread_id].append({"kind": kind, "agent": agent, "detail": detail})


def jamaican_trn_detector(text: str) -> list[dict]:
    """Custom PII detector for trn: a TRN is 9 digits, written 987-654-321 or 987654321.
    Returns one dict per TRN found: type, value, and where it starts/ends in the text."""
    # Swap punctuation for spaces, so positions in scan match text.
    scan = text
    for ch in ",.;:()'\"?!":
        scan = scan.replace(ch, " ")
    found, start = [], 0
    for word in scan.split():
        pos = scan.find(word, start)
        start = pos + len(word)
        parts = word.split("-")
        one_block = len(parts) == 1 and len(word) == 9 and word.isdigit()                    # 987654321
        three_blocks = len(parts) == 3 and all(len(p) == 3 and p.isdigit() for p in parts)   # 987-654-321
        if one_block or three_blocks:
            found.append({"type": "trn", "value": text[pos:start], "start": pos, "end": start})
    return found


def on_tool_error(exc: Exception, request) -> str | None:
    """ToolErrorMiddleware calls this when a tool raises an error.
    Returning text turns the error into a message the model can read; None lets it crash."""
    name = request.tool_call["name"]
    if isinstance(exc, ValueError):       # the errors our tools raise on purpose
        record("tool_error", "middleware", f"{name}: ValueError caught by ToolErrorMiddleware")
        return f"Tool `{name}` failed with ValueError: {exc} Correct the input or tell the user what is wrong."
    return None


def build_supervisor_middleware():
    return [
        PIIMiddleware("email"),                                   # PII: redact emails before the LLM sees them
        PIIMiddleware("trn", detector=jamaican_trn_detector),     # PII: redact TRNs using custom detector
        ToolCallLimitMiddleware(run_limit=10),                    # Limits: max 10 tool calls per question
        HumanInTheLoopMiddleware(interrupt_on={                   # HITL: these tools pause for human review
            # Keys must be the exact tool names in tools.py. True = approve, edit, reject or respond.
            "issue_traffic_notice": True,
            "notify_email": True,
            "log_sighting_report": True,
        }),        
        ModelRetryMiddleware(max_retries=3),      # Retry: if the model fails, try again up to 3 times           
        ToolErrorMiddleware(on_tool_error),       # ToolError: if a tool raises an error, call on_tool_error() to handle it               
    ]


def build_subagent_middleware():
    return [
        ModelRetryMiddleware(max_retries=3),            
        ToolErrorMiddleware(on_tool_error),  
    ]