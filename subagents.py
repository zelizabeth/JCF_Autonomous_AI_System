#subagents.py
"""Subagents: Two specialised worker subagents that the supervisor assigns tasks for it to answer.

Each specialised worker is its own agent that the supervisor agent sees and calls as tools. 
Inside each specialist tool, the agent behind it starts a new message list containing only the 
question the supervisor wrote. Then the final answer in the message list is returned to the supervisor agent.
"""

# -------------------------------------------------------------- IMPORTS ------------------------------------------------------------------

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.runnables import RunnableConfig

from middleware import build_subagent_middleware, record
from tools import CRIME_TOOLS, TRAFFIC_TOOLS

# -------------------------------------------------------------- PROMPTS ------------------------------------------------------------------
TRAFFIC_PROMPT = """You are a JCF Traffic Fine Specialist.
You can only answer questions about the Jamaica Constabulary Force traffic fine schedule.
Rules:
1. Always use the available tools to get figures and never use your own knowledge.
2. Use lookup_fine_by_section when a section code is given. One section can cover several offences:
choose the row whose description matches the situation and say which CONS# you used.
3. When only a description of the offence is given, use find_fines_by_keywords.
4. For calculating totals of more than one fine, always call calculate_total_fine with the CONS# numbers.
5. If an error occurs from a tool, report it and do not invent a figure.
6. Reply concisely with the offence, section, fine (JMD), demerit points, and any total."""

CRIME_PROMPT = """You are a JCF Crime Statistics Analyst.
You can only answer questions about divisional crime statistics (2025 vs 2026) and Jamaica's historical murder counts.
Rules:
1. Always use the available tools to get figures and never use your own knowledge.
2. Use get_division_crime_stats for a named division, rank_divisions_by_change for 'highest/lowest/most'
questions across divisions, get_national_murder_counts for national murder totals by year.
3. When comparing divisions, include the 2025 value, the 2026 value and the percentage (%) change stating whether it is an increase or decrease.
4. If a year or a division is not in the data, state this clearly. Never invent figures.
5. Reply concisely with the numbers and no more than 20 words interpretation."""

#-------------------------------------------------------------- SUBAGENTS ------------------------------------------------------------------

def create_subagents(model):
    traffic_agent = create_agent(
        model, 
        tools=TRAFFIC_TOOLS, 
        system_prompt=TRAFFIC_PROMPT,
        middleware=build_subagent_middleware()
    )

    crime_agent = create_agent(
        model, 
        tools=CRIME_TOOLS, 
        system_prompt=CRIME_PROMPT,
        middleware=build_subagent_middleware()
    )

    def run(agent, name: str, task: str, config: RunnableConfig) -> str:
        thread_id = config["configurable"]["thread_id"]
        # Context Quarantine: the specialist never sees the supervisor's chat.
        response = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user", 
                        "content": task
                    }
                ]
            },
            config={"configurable": {"thread_id": thread_id}}
        )
        messages = response["messages"]
        for m in messages:
            if m.type == "tool":
                for line in str(m.content).split("\n"):
                    if line.startswith("[Source: "):
                        record("source", name, line[len("[Source: "):].rstrip("]"))
        record("delegation", name, f"{len(messages)} messages stayed inside {name}; only the final answer was returned") 
        return messages[-1].content

    #-------------------------------------------------------------- AGENT TOOLS ------------------------------------------------------------------
    @tool
    def traffic_fine_specialist(task: str, config: RunnableConfig) -> str:
        """
        Assign all traffic-fine questions to the Traffic Fine Specialist.
        Use for fine amounts, demerit points, section codes and fine totals.
        The specialist cannot access earlier messages. Write the task as a full question that can make sense on its own.

        Example:
            task = "What are the fines for driving without a licence (Section 20(4)) and failing
                    to yield at a pedestrian crossing (Section 83(3)), and what is the total?"
        """
        return run(traffic_agent, "traffic_fine_specialist", task, config)

    @tool
    def crime_statistics_analyst(task: str, config: RunnableConfig) -> str:
        """
        Assign all crime-statistics questions to the Crime Statistics Analyst.
        Use for divisional 2025 vs 2026 comparisons, rankings and national murder counts.
        The analyst cannot access earlier messages. Write the task as a full question that can make sense on its own.

        Example:
            task = "Compare the 2025 and 2026 murder counts for St. James and Westmoreland."
        """
        return run(crime_agent, "crime_statistics_analyst", task, config)

    return [traffic_fine_specialist, crime_statistics_analyst]