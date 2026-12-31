from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy
from pydantic import ValidationError

from agents.research_agent import research_agent
from agents.reviewer_agent import reviewer_agent
from agents.writer_agent import writer_agent


# Shared workflow state
class AgentState(TypedDict, total=False):
    topic: str
    research: str
    article: str
    review: dict


# Research node
def research_node(state: AgentState):
    print("Running Research Agent...")

    return {"research": research_agent(state["topic"])}


# Writer node
def writer_node(state: AgentState):
    print("Running Writer Agent...")

    return {"article": writer_agent(state["research"])}


# Reviewer node
def reviewer_node(state: AgentState):
    print("Running Reviewer Agent...")

    return {"review": reviewer_agent(state["topic"], state["article"])}


# Create workflow
workflow = StateGraph(AgentState)

# Register nodes
workflow.add_node("researcher", research_node)
workflow.add_node("writer", writer_node)
workflow.add_node(
    "reviewer",
    reviewer_node,
    retry_policy=RetryPolicy(max_attempts=2, retry_on=ValidationError),
)

# Connect nodes
workflow.add_edge(START, "researcher")
workflow.add_edge("researcher", "writer")
workflow.add_edge("writer", "reviewer")
workflow.add_edge("reviewer", END)

# Compile workflow
app = workflow.compile()
