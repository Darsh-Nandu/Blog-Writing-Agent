"""The agent, as a LangGraph graph.

    choose_strategy > review_strategy > research > plan_outline > review_outline
        > write_section (one per section, in parallel) > check_sections > edit_post

The two review steps wait for a person. Both can also send the run back a step.
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from blog_agent.graph.planning import (
    choose_strategy,
    plan_outline,
    research,
    review_outline,
    review_strategy,
)
from blog_agent.graph.state import SectionTask, State, Stopped, Tools
from blog_agent.graph.writing import check_sections, edit_post, write_section

__all__ = ["State", "Stopped", "Tools", "build_graph"]


def build_graph(
    checkpointer: BaseCheckpointSaver[str],
) -> CompiledStateGraph[State, Tools, State, State]:
    graph = StateGraph(State, context_schema=Tools)
    graph.add_node("choose_strategy", choose_strategy)
    graph.add_node("review_strategy", review_strategy)
    graph.add_node("research", research)
    graph.add_node("plan_outline", plan_outline)
    graph.add_node("review_outline", review_outline)
    graph.add_node("write_section", write_section, input_schema=SectionTask)
    graph.add_node("check_sections", check_sections)
    graph.add_node("edit_post", edit_post)

    graph.add_edge(START, "choose_strategy")
    graph.add_edge("choose_strategy", "review_strategy")
    graph.add_edge("research", "plan_outline")
    graph.add_edge("plan_outline", "review_outline")
    graph.add_edge("write_section", "check_sections")
    graph.add_edge("edit_post", END)
    return graph.compile(checkpointer=checkpointer)
