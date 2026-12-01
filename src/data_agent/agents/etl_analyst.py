from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from data_agent.models.schema import ETLAgentSchema
from data_agent.utils.pick_llm import llm_model
from data_agent.utils.etl_tools import ETLTools, resolve_data_path

from langgraph.graph import StateGraph, START, END
from langchain.tools import tool


@tool
def extract_data_tool(url: str, storage_path: str, format: str) -> str:
    """Extract JSON data from the specified URL and save it in the desired format.

    Args:
        url (str): The URL of the JSON API
        storage_path (str): Output directory, relative to the data_agent package or absolute
        format (str): Output format: "json", "csv", or "parquet"

    Returns:
        str: A message indicating the result of the extraction process
    """
    etl_tools = ETLTools()
    return etl_tools.extract_data(url, storage_path, format)


@tool
def transform_data_tool(
    file_path: str, storage_path: str, output_format: str, user_question: str
) -> str:
    """Transform data from the specified file and load it into the given storage path with the desired output format.

    Args:
        file_path (str): Input file, relative to the data_agent package or absolute
        storage_path (str): Output directory, relative to the data_agent package or absolute
        output_format (str): The format in which to save the transformed data (e.g., "json", "csv", "parquet")

    Returns:
        str: A message indicating the result of the transformation and loading process
    """
    if output_format not in {"json", "csv", "parquet"}:
        return f"Unsupported format: {output_format}"

    etl_tools = ETLTools()
    input_path = resolve_data_path(file_path)
    output_directory = resolve_data_path(storage_path)
    output_path = output_directory / f"data.{output_format}"
    sample_data = etl_tools.transform_load_context(str(input_path))

    llm = llm_model("mid")

    prompt = f"""
    you are an python ETL expert who uses Pandas to analyze and transform data. You need to provide only the Pandas code that will help to perform the right ETL operations as per user's question
    Do not include any explanations, only provide the Pandas code. The code should be in a format that can be directly executed in a Python environment with Pandas installed 
    Don't write anything other than the Pandas code. \n
    
    Create the Pandas dataframe from the data stored in the file at {str(input_path)!r} and then
    perform the necessary transformations on it using Pandas to achieve the desired output format: {output_format}
    and save the data to the file {str(output_path)!r} in the specified output format: {output_format}
    
    here's the user's question:
    User's question: {user_question}
    
    here's the context data from the file:
    {sample_data}
    """
    response = llm.invoke(prompt)
    refined_response = response.content.strip()
    if refined_response.startswith("```"):
        refined_response = refined_response.removeprefix("```").removeprefix("python")
        refined_response = refined_response.removesuffix("```").strip()
    output_directory.mkdir(parents=True, exist_ok=True)
    results = etl_tools.execute_code(refined_response)
    if results != "Code executed successfully.":
        return results
    if not output_path.is_file():
        return f"Failed to transform data: output file was not created at {output_path}"
    return f"The data is transformed and saved successfully. Storage path: {output_path} and output format: {output_format}"


tools = [extract_data_tool, transform_data_tool]
llm = llm_model("mid")
llm_bind = llm.bind_tools(tools)


def llm_node(state: ETLAgentSchema):
    """Process the state of the ETL agent and perform the necessary ETL
    operations based on the provided messages and user query.

    Args:
        state (ETLAgentSchema): The current state of the ETL agent, including messages and user query.
    """

    instructions = """
    You are a Python ETL expert who has an access to the necessary tools that can perform data extraction, 
    transformation, and loading operations. You will be provided with a user's question and you will 
    need to perform the appropriate ETL operations to address the user's question.
    If the operation is performed then inform the user about the success and provide the storage path and output format 
    and end the conversation.
    """
    response = llm_bind.invoke([SystemMessage(content=instructions), *state.messages])
    return {"messages": [response]}


def tool_node(state: ETLAgentSchema):
    """Process the state of the ETL agent and invoke the appropriate tool based on the user's question.

    Args:
        state (ETLAgentSchema): The current state of the ETL agent, including messages and user query.
    """

    tools_by_name = {tool.name: tool for tool in tools}

    tools_results = []

    tool_calls = state.messages[-1].tool_calls if state.messages else None

    for tool_call in tool_calls or []:
        selected_tool = tools_by_name[tool_call["name"]]
        observation = selected_tool.invoke(tool_call["args"])

        tools_results.append(
            ToolMessage(content=observation, tool_call_id=tool_call["id"])
        )

    return {"messages": tools_results}


etl_analyst_graph = StateGraph(ETLAgentSchema)
etl_analyst_graph.add_node("llm_node", llm_node)
etl_analyst_graph.add_node("tool_node", tool_node)
etl_analyst_graph.add_edge(START, "llm_node")


def is_tool_call(state: ETLAgentSchema):
    tool_calls = state.messages[-1].tool_calls if state.messages else None

    if tool_calls:
        return "tool_node"
    else:
        return "end"


etl_analyst_graph.add_conditional_edges(
    "llm_node", is_tool_call, {"tool_node": "tool_node", "end": END}
)

etl_analyst_graph.add_edge("tool_node", "llm_node")

etl_analyst = etl_analyst_graph.compile()
if __name__ == "__main__":

    from IPython.display import Image

    img = Image(etl_analyst.get_graph().draw_mermaid_png())
    with open("etl_analyst_graph.png", "wb") as f:
        f.write(etl_analyst.get_graph().draw_mermaid_png())

    # response = etl_analyst.invoke(
    #     {
    #         "messages": [
    #             HumanMessage(
    #                 content="extract the data from the API endpoint 'https://pokeapi.co/api/v2/pokemon/1' and save it to data/extract folder in csv format."
    #             )
    #         ]
    #     }
    # )

    response = etl_analyst.invoke(
        {
            "messages": [
                HumanMessage(
                    content="""I want to transform the data stored in data/extract/data.csv and save it to data/transform folder in csv format.
                        The transformation should filter the data to show bulbasaur pokemon only.
                        """
                )
            ]
        }
    )

    print(response)
