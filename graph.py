from langgraph.graph import StateGraph, START, END

from state import DynamicRiskState

from agents.data_agent import data_agent
from agents.quant_agent import quant_agent
from agents.research_agent import research_agent
from agents.sentiment_agent import sentiment_agent
from agents.pd_agent import pd_agent
from agents.macro_agent import macro_agent
from agents.synthesis_agent import synthesis_agent
from agents.conflict_agent import conflict_agent
from agents.memo_agent import memo_agent
from agents.human_review_agent import human_review_agent


def build_graph():

    builder = StateGraph(DynamicRiskState)

    builder.add_node("data_agent", data_agent)
    builder.add_node("quant_agent", quant_agent)
    builder.add_node("research_agent", research_agent)
    builder.add_node("sentiment_agent", sentiment_agent)
    builder.add_node("pd_agent", pd_agent)
    builder.add_node("macro_agent", macro_agent)
    builder.add_node("risk_synthesis", synthesis_agent)
    builder.add_node("conflict_resolution", conflict_agent)
    builder.add_node("memo_generation", memo_agent)
    builder.add_node("human_review", human_review_agent)

    builder.add_edge(START, "data_agent")
    builder.add_edge("data_agent", "quant_agent")
    builder.add_edge("data_agent", "research_agent")
    builder.add_edge("data_agent", "sentiment_agent")
    builder.add_edge("data_agent", "macro_agent")

    builder.add_edge("quant_agent", "pd_agent")

    builder.add_edge(["research_agent", "sentiment_agent", "macro_agent", "pd_agent"], "risk_synthesis")

    builder.add_edge("risk_synthesis", "conflict_resolution")
    builder.add_edge("conflict_resolution", "memo_generation")
    builder.add_edge("memo_generation", "human_review")
    builder.add_edge("human_review", END)

    return builder.compile()


graph = build_graph()