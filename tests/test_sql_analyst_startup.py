import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace


SCRIPT = Path(__file__).resolve().parents[1] / "src/data_agent/agents/sql-analyst.py"


class SqlAnalystStartupTests(unittest.TestCase):
    def test_direct_script_execution_renders_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "sitecustomize.py").write_text(
                "from langchain_core.runnables.graph import Graph\n"
                "Graph.draw_mermaid_png = lambda self: b'graph image'\n"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, [directory, env.get("PYTHONPATH")])
            )
            subprocess.run(
                [sys.executable, str(SCRIPT)], cwd=directory, env=env, check=True
            )
            self.assertEqual((path / "sql_analyst_graph.png").read_bytes(), b"graph image")

    def test_import_and_conditional_graph_edges(self):
        module = importlib.import_module("data_agent.agents.sql-analyst")
        self.assertEqual(module.is_safe_sql_edge(SimpleNamespace(is_safe=True)), "execute_sql")
        self.assertEqual(module.is_safe_sql_edge(SimpleNamespace(is_safe=False)), "not_safe_query")

        edges = module.sql_analyst.get_graph().edges
        classification_edges = {
            (edge.target, edge.conditional)
            for edge in edges
            if edge.source == "classify_query"
        }
        self.assertEqual(
            classification_edges, {("execute_sql", True), ("not_safe_query", True)}
        )


if __name__ == "__main__":
    unittest.main()
