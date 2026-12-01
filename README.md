# Choosing an LLM

`data_agent.utils.pick_llm.pick_llm(tier)` returns the provider model ID for a tier:

| Tier | Default model |
| --- | --- |
| `low` | `gpt-5.6-luna` |
| `mid` | `gpt-6.1-terra` |
| `high` | `gpt-6.1-sol` |

Use the returned ID when creating a LangChain chat model:

```python
from langchain_openai import ChatOpenAI
from data_agent.utils.pick_llm import pick_llm

llm = ChatOpenAI(model=pick_llm("mid"))
```

Override any default with an environment variable, for example:

```sh
export DATA_AGENT_LLM_MID="your-provider-model-id"
```

The matching variables are `DATA_AGENT_LLM_LOW`, `DATA_AGENT_LLM_MID`, and
`DATA_AGENT_LLM_HIGH`. Tier names are case-insensitive. An unknown tier or an
empty override raises `ValueError`.

`llm_model(tier)` leaves temperature unset so the provider's default is used,
including for models that do not support custom temperature values.

# Data agent graph

Install the project and its dependencies with `uv sync`, set `OPENAI_API_KEY`,
then run from the project root:

```sh
uv run python -m data_agent.agents.data_agent
```

This creates `data_agent_graph.png` in the current directory using the Mermaid
rendering service, which requires network access. The script can also be run
directly after installation with `uv run python src/data_agent/agents/data_agent.py`.

# SQL analyst graph

Install the project and its dependencies with `uv sync`, then run:

```sh
uv run python src/data_agent/agents/sql-analyst.py
```

This creates `sql_analyst_graph.png` in the current directory. Graph rendering
uses the Mermaid rendering service and requires network access. The analyst can
also be imported without rendering the graph:

```python
from importlib import import_module

sql_analyst = import_module("data_agent.agents.sql-analyst").sql_analyst
```

# ETL analyst graph

Set `OPENAI_API_KEY` and, if necessary, configure `DATA_AGENT_LLM_MID` with a
tool-capable model available from your provider. Run the ETL analyst example
with:

```sh
uv run python src/data_agent/agents/etl_analyst.py
```

The example renders the graph using the Mermaid rendering service and sends
the request to the model. The model may invoke ETL tools that access URLs or
write files. To use the graph in another application, compile
`etl_analyst_graph` and invoke it with a `messages` list of LangChain messages.

The extraction tool reads a JSON API response and saves normalized data as
`data.json`, `data.csv`, or `data.parquet` in the requested directory. Relative
output paths are resolved from `src/data_agent`, so `data/extract` refers to
`src/data_agent/data/extract`. Parquet output requires a pandas-compatible
Parquet engine such as `pyarrow`.

The transform tool uses the same path convention for its input file and output
directory, and asks the model-generated code to write `data.<format>` inside
that directory. Generated code is executed locally with the application's
permissions; use the tool only with trusted models and requests.