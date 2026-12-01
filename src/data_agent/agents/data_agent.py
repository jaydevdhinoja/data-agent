import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from langchain.messages import HumanMessage

from data_agent.utils.pick_llm import llm_model
from data_agent.models.schema import DataAgentSchema, RouterSchema

from langgraph.graph import StateGraph, START, END
from data_agent.agents.etl_analyst import etl_analyst
from data_agent.agents.sql_analyst import sql_analyst

llm = llm_model("mid")

llm_router = llm.with_structured_output(RouterSchema)


def router_node(state: DataAgentSchema):
    """Router node for the Data Agent.

    Args:
        state (DataAgentSchema): The current state of the Data Agent.

    Returns:
        RouterSchema: The router's decision based on the current state.
    """

    messages = state.messages[-1].content
    response = llm_router.invoke(messages).model_dump()
    print("======================== response ========================", response)
    state.router_response = response["answer"]
    return state


def etc_node(state: DataAgentSchema):
    """ETC node for the Data Agent.

    Args:
        state (DataAgentSchema): The current state of the Data Agent.

    Returns:
        DataAgentSchema: The updated state after processing the ETC node.
    """

    message = state.messages[-1].content
    response = etl_analyst.invoke({"messages": [HumanMessage(content=f"{message}")]})
    state.messages = state.messages + [response]
    return state


def sql_node(state: DataAgentSchema):
    """SQL node for the Data Agent.

    Args:
        state (DataAgentSchema): The current state of the Data Agent.

    Returns:
        DataAgentSchema: The updated state after processing the SQL node.
    """

    message = state.messages[-1].content
    input_schema = {
        "messages": [],
        "user_query": f"{message}",
        "curated_question": "",
        "prompt_query_context": "",
        "is_safe": False,
        "comments": "",
        "generated_query": "",
        "sql_query_result": "",
        "final_result": "",
    }
    response = sql_analyst.invoke(input_schema)
    state.messages = state.messages + [response]
    return state


data_agent_graph = StateGraph(DataAgentSchema)
data_agent_graph.add_node("router_node", router_node)
data_agent_graph.add_node("etc_node", etc_node)
data_agent_graph.add_node("sql_node", sql_node)
data_agent_graph.add_edge(START, "router_node")


def route_edge(state: DataAgentSchema):
    if state.router_response == "etl":
        return "etc_node"
    elif state.router_response == "sql":
        return "sql_node"
    raise ValueError(f"Invalid router response: {state.router_response}")


data_agent_graph.add_conditional_edges(
    "router_node",
    route_edge,
    {"etc_node": "etc_node", "sql_node": "sql_node"},
)
data_agent_graph.add_edge("etc_node", END)
data_agent_graph.add_edge("sql_node", END)

data_agent = data_agent_graph.compile()
if __name__ == "__main__":
    from IPython.display import Image

    img = Image(data_agent.get_graph().draw_mermaid_png())
    with open("data_agent_graph.png", "wb") as f:
        f.write(data_agent.get_graph().draw_mermaid_png())
