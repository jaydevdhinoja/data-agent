import os

from langchain.messages import AIMessage, HumanMessage

from data_agent.utils.pick_llm import llm_model
from data_agent.models.schema import AgentSchema, ClassificationSchema
from data_agent.utils.database import DatabaseUtil

from langgraph.graph import StateGraph, START, END


def analyse_user_query(state: AgentSchema) -> AgentSchema:
    """Analyse the user's query and generate a curated version of it.

    Args:
        state (AgentSchema): The current state of the agent containing the user's query.

    Returns:
        AgentSchema: The updated state of the agent with the curated query and updated messages.
    """
    user_query = state.user_query
    llm = llm_model("low")

    response = llm.invoke(f"Analyse the following user query: {user_query}")
    state.curated_question = response.content
    state.messages = state.messages + [HumanMessage(content=response.content)]
    return state


def prompt_query_context(state: AgentSchema) -> AgentSchema:
    """Generate the prompt context for the SQL query based on the curated user query and database schema details.

    Args:
        state (AgentSchema): The current state of the agent containing the curated user query.

    Returns:
        AgentSchema: The updated state of the agent with the generated prompt context.
    """
    curated_question = state.curated_question

    conn_details = {
        "host": os.environ["DB_HOST"],
        "port": int(os.environ["DB_PORT"]),
        "database": os.environ["DB_NAME"],
        "user": os.environ["DB_USER"],
        "password": os.environ["DB_PASSWORD"],
    }
    connection = DatabaseUtil(conn_details)

    schema_info = connection.schema_details(os.environ["DB_SCHEMA_NAME"])

    prompt_context = f"""
    You are an SQL analyst agent. Your task is to convert the user's natural language 
    query into Postgres SQL query that can be executed on the database. You are provided 
    with the user's original query and the schema details of the database, including
    table names, column names, data types, and sample data for each table so that 
    you can understand the structure of the database and generate an accurate SQL query.
    Unless user explicitly asks for specific number of rows, always limit the output to 10 rows.
    Note - Just generate the SQL query without any explanation or additional text because
    this query will be executed directly on the database. So, the output should be SQL
    ready to be executed without any modifications.  
    
    User's Original Query: {curated_question}

    Database Schema Details:
    {schema_info}"""

    state.prompt_query_context = prompt_context

    return state


def generate_sql_query(state: AgentSchema) -> AgentSchema:
    """Generate an SQL query based on the curated user query and database schema context.

    Args:
        state (AgentSchema): The current state of the agent containing the curated user query and database schema context.

    Returns:
        AgentSchema: The updated state of the agent with the generated SQL query.
    """
    prompt_context = state.prompt_query_context
    llm = llm_model("mid")

    response = llm.invoke(prompt_context)
    state.generated_query = response.content
    return state


def classify_query(state: AgentSchema) -> AgentSchema:
    """Classify the generated SQL query as safe or unsafe based on potential risks.

    Args:
        state (AgentSchema): The current state of the agent containing the generated SQL query.

    Returns:
        AgentSchema: The updated state of the agent with the classification result and comments.
    """
    generated_query = state.generated_query

    llm = llm_model("mid")
    llm_classification = llm.with_structured_output(ClassificationSchema)
    prompt = f"""You are an SQL analyst agent. Your task is to classify SQL queries as safe 
    or unsafe. The sql query should be evaluated for potential risks such as SQL injection, 
    data leaks, or any unsafe operations. Neither the query nor its execution should compromise the security or integrity of the database and 
    should not contain INSERT, UPDATE, DELETE, DROP, ALTER or any other modifying statements. If the query violates any of these rules, classify it as unsafe.
    otherwise, classify it as safe. Additionally, provide comments explaining the reasoning behind the classification.
    Here is the SQL query to classify: {generated_query}"""

    response = llm_classification.invoke(prompt).model_dump()
    state.is_safe = response["classification"] == "safe"
    state.comments = response["comments"]
    return state


def not_safe_query(state: AgentSchema) -> AgentSchema:
    """Handle the scenario when the SQL query is classified as not safe.

    Args:
        state (AgentSchema): The current state of the agent containing the classification result.

    Returns:
        AgentSchema: The updated state of the agent with appropriate comments for the unsafe query.
    """
    if not state.is_safe:

        state.final_result = f"The Generated SQL query is classified as unsafe due to potential risks. The reason provided by the judge is: {state.comments}"
        state.messages = state.messages + [AIMessage(content=state.final_result)]
    return state


def execute_sql(state: AgentSchema) -> AgentSchema:
    """Execute the generated SQL query if it is classified as safe.

    Args:
        state (AgentSchema): The current state of the agent containing the generated SQL query and its classification.

    Returns:
        AgentSchema: The updated state of the agent with the SQL query result.
    """

    if state.is_safe:
        db_config = {
            "host": os.getenv("DB_HOST"),
            "port": int(os.getenv("DB_PORT")),
            "database": os.getenv("DB_NAME"),
            "user": os.getenv("DB_USER"),
            "password": os.getenv("DB_PASSWORD"),
        }
        db_util = DatabaseUtil(
            db_config
        )  # Assuming db_config is available in the scope
        state.sql_query_result = db_util.execute_sql(state.generated_query)
    return state


def generate_final_answer(state: AgentSchema) -> AgentSchema:
    """Generate the final answer based on the SQL query execution and classification.

    Args:
        state (AgentSchema): The current state of the agent containing the SQL query result and classification.

    Returns:
        AgentSchema: The updated state of the agent with the final answer.
    """
    query_result = state.sql_query_result if state.is_safe else None
    curated_question = (
        state.curated_question if hasattr(state, "curated_question") else None
    )

    prompt = f"""
    You are an SQL Analyst agent. Your task is to provide a final answer based on the curated question and the SQL query result.
    The final answer should be concise, clear and directly address the curated question. Avoid including any SQL code or technical details.
    The final answer should be in natural language, easily understandable by a non-technical user. If the query_result is empty or does not exist, provide an appropriate explanation instead of leaving it blank and explain why the result is not available.
    Here is the query result: {query_result}
    Here is the curated question: {curated_question}
    """

    llm = llm_model("low")
    llm_response = llm.invoke(prompt)
    state.final_result = llm_response.content
    state.messages = state.messages + [AIMessage(content=llm_response.content)]
    return state


sql_agent_graph = StateGraph(AgentSchema)

sql_agent_graph.add_node("analyse_user_query", analyse_user_query)
sql_agent_graph.add_node("prompt_query_context", prompt_query_context)
sql_agent_graph.add_node("generate_sql_query", generate_sql_query)
sql_agent_graph.add_node("classify_query", classify_query)
sql_agent_graph.add_node("not_safe_query", not_safe_query)
sql_agent_graph.add_node("execute_sql", execute_sql)
sql_agent_graph.add_node("generate_final_answer", generate_final_answer)

sql_agent_graph.add_edge(START, "analyse_user_query")
sql_agent_graph.add_edge("analyse_user_query", "prompt_query_context")
sql_agent_graph.add_edge("prompt_query_context", "generate_sql_query")
sql_agent_graph.add_edge("generate_sql_query", "classify_query")


def is_safe_sql_edge(state: AgentSchema) -> str:
    is_safe = state.is_safe if hasattr(state, "is_safe") else False

    if is_safe:
        return "execute_sql"
    else:
        return "not_safe_query"


sql_agent_graph.add_conditional_edges(
    "classify_query",
    is_safe_sql_edge,
    {"execute_sql": "execute_sql", "not_safe_query": "not_safe_query"},
)
sql_agent_graph.add_edge("execute_sql", "generate_final_answer")
sql_agent_graph.add_edge("generate_final_answer", END)
sql_agent_graph.add_edge("not_safe_query", END)


sql_analyst = sql_agent_graph.compile()

if __name__ == "__main__":

    from IPython.display import Image

    img = Image(sql_analyst.get_graph().draw_mermaid_png())
    with open("sql_analyst_graph.png", "wb") as f:
        f.write(sql_analyst.get_graph().draw_mermaid_png())

    input_schema: AgentSchema = {
        "messages": [],
        "user_query": "how many users are there from Vancouver?",
        "curated_question": "",
        "prompt_query_context": "",
        "is_safe": False,
        "comments": "",
        "generated_query": "",
        "sql_query_result": "",
        "final_result": "",
    }

    sql_analyst_response = sql_analyst.invoke(input_schema)
    print(
        "***************************************************************************************"
    )
    print(sql_analyst_response["user_query"])
    print(
        "***************************************************************************************"
    )
    print(sql_analyst_response["curated_question"])
    print(
        "***************************************************************************************"
    )
    print(sql_analyst_response["prompt_query_context"])
    print(
        "***************************************************************************************"
    )
    print(sql_analyst_response["is_safe"])
    print(
        "***************************************************************************************"
    )
    print(sql_analyst_response["generated_query"])
    print(
        "***************************************************************************************"
    )
    print(sql_analyst_response["sql_query_result"])
    print(
        "***************************************************************************************"
    )
    print(sql_analyst_response["final_result"])
