from pydantic import BaseModel, Field
from typing import Annotated, Literal
from operator import add


class AgentSchema(BaseModel):
    messages: Annotated[list, add] = Field(
        ..., description="List of messages for the SQL agent"
    )
    user_query: str = Field(..., description="Original user query")
    curated_question: str = Field(..., description="Curated user question")
    prompt_query_context: str = Field(
        ...,
        description="A detailed prompt query for the SQL agent which will help generate accurate SQL queries",
    )
    is_safe: bool = Field(
        ..., description="Indicates if the SQL query is considered safe"
    )
    comments: str = Field(..., description="Comments regarding the SQL query")
    generated_query: str = Field(..., description="Generated SQL query")
    sql_query_result: str = Field(..., description="Result of the executed SQL query")
    final_result: str = Field(
        ..., description="Final result after processing the SQL query"
    )


class ClassificationSchema(BaseModel):
    classification: Literal["safe", "unsafe"] = Field(
        ..., description="Classification of the SQL query as safe or unsafe"
    )
    comments: str = Field(
        ..., description="Comments regarding the classification of the SQL query"
    )


class ETLAgentSchema(BaseModel):
    messages: Annotated[list, add] = Field(
        ..., description="List of messages for the ETLAgent"
    )


class RouterSchema(BaseModel):
    answer: Literal["sql", "etl"] = Field(
        ..., description="Router's decision on whether to use SQL or ETL"
    )
    comments: str = Field(..., description="Comments regarding the router's decision")


class DataAgentSchema(BaseModel):
    messages: Annotated[list, add] = Field(
        ..., description="List of messages for the Data Agent"
    )
    router_response: str = Field(
        ..., description="Router's response for the Data Agent"
    )
