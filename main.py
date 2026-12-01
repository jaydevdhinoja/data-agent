from agents.data_agent import data_agent
from langchain_core.messages import HumanMessage

response = data_agent.invoke(
    {
        "messages": [
            HumanMessage(
                content="What are different types of payment methods we have in our database?"
            )
        ],
        "router_response": "",
    }
)

print(response)
