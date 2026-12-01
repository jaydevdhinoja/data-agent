import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from langchain.messages import AIMessage, HumanMessage


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src/data_agent/agents/data_agent.py"

with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
    agent = importlib.import_module("data_agent.agents.data_agent")


class DataAgentTests(unittest.TestCase):
    def test_graph_routes_to_selected_analyst_without_duplicating_messages(self):
        question = HumanMessage(content="Please help")
        for route in ("etl", "sql"):
            with self.subTest(route=route):
                router = Mock()
                router.invoke.return_value.model_dump.return_value = {
                    "answer": route,
                    "comments": "selected",
                }
                etl = Mock()
                etl.invoke.return_value = {"messages": [question, AIMessage(content="ETL result")]}
                sql = Mock()
                sql.invoke.return_value = {"final_result": "SQL result"}
                with patch.object(agent, "llm_router", router), patch.object(
                    agent, "etl_analyst", etl
                ), patch.object(agent, "sql_analyst", sql):
                    result = agent.data_agent_graph.compile().invoke(
                        {"messages": [question], "router_response": ""}
                    )

                self.assertEqual(result["router_response"], route)
                self.assertEqual(
                    result["messages"],
                    [question, AIMessage(content=f"{route.upper()} result")],
                )
                self.assertEqual(etl.invoke.call_count, int(route == "etl"))
                self.assertEqual(sql.invoke.call_count, int(route == "sql"))

    def test_direct_and_module_execution_render_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "sitecustomize.py").write_text(
                "from langchain_core.runnables.graph import Graph\n"
                "Graph.draw_mermaid_png = lambda self: b'graph image'\n"
            )
            env = os.environ.copy()
            env["OPENAI_API_KEY"] = "test-key"
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, [directory, env.get("PYTHONPATH")])
            )
            for arguments in ([str(SCRIPT)], ["-m", "data_agent.agents.data_agent"]):
                with self.subTest(arguments=arguments):
                    output = path / "data_agent_graph.png"
                    if output.exists():
                        output.unlink()
                    subprocess.run(
                        [sys.executable, *arguments], cwd=directory, env=env, check=True
                    )
                    self.assertEqual(output.read_bytes(), b"graph image")


if __name__ == "__main__":
    unittest.main()
