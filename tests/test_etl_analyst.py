import importlib
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
import pandas as pd


with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
    etl = importlib.import_module("data_agent.agents.etl_analyst")


class EtlAnalystGraphTests(unittest.TestCase):
    def test_graph_returns_model_answer_without_duplicating_history(self):
        question = HumanMessage(content="What can you do?")
        answer = AIMessage(content="I can help with ETL.")
        model = Mock()
        model.invoke.return_value = answer

        with patch.object(etl, "llm_bind", model):
            result = etl.etl_analyst_graph.compile().invoke({"messages": [question]})

        self.assertEqual(result["messages"], [question, answer])
        prompt = model.invoke.call_args.args[0]
        self.assertIsInstance(prompt[0], SystemMessage)
        self.assertEqual(prompt[1:], [question])

    def test_graph_invokes_named_tools_and_continues_with_tool_results(self):
        question = HumanMessage(content="Extract and transform data.")
        tool_request = AIMessage(
            content="",
            tool_calls=[
                {"name": "extract", "args": {"url": "example"}, "id": "call-1"},
                {"name": "transform", "args": {"path": "input"}, "id": "call-2"},
            ],
        )
        answer = AIMessage(content="Saved the transformed data.")
        model = Mock()
        model.invoke.side_effect = [tool_request, answer]
        extract = Mock(name="extract_tool")
        extract.name = "extract"
        extract.invoke.return_value = "extracted"
        transform = Mock(name="transform_tool")
        transform.name = "transform"
        transform.invoke.return_value = "transformed"

        with patch.object(etl, "llm_bind", model), patch.object(
            etl, "tools", [extract, transform]
        ):
            result = etl.etl_analyst_graph.compile().invoke({"messages": [question]})

        extract.invoke.assert_called_once_with({"url": "example"})
        transform.invoke.assert_called_once_with({"path": "input"})
        messages = result["messages"]
        self.assertEqual(len(messages), 5)
        self.assertEqual(messages[:2], [question, tool_request])
        self.assertIsInstance(messages[2], ToolMessage)
        self.assertEqual((messages[2].content, messages[2].tool_call_id), ("extracted", "call-1"))
        self.assertIsInstance(messages[3], ToolMessage)
        self.assertEqual((messages[3].content, messages[3].tool_call_id), ("transformed", "call-2"))
        self.assertEqual(messages[4], answer)
        self.assertEqual(model.invoke.call_args_list[1].args[0][1:], messages[:-1])


class TransformToolTests(unittest.TestCase):
    def test_relative_paths_work_through_sample_and_generated_code(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data/extract/data.csv"
            output = root / "data/transform/data.csv"
            source.parent.mkdir(parents=True)
            source.write_text("name\nbulbasaur\npikachu\n")
            code = (
                "import pandas as pd\n"
                f"df = pd.read_csv({str(source)!r})\n"
                f"df[df['name'] == 'bulbasaur'].to_csv({str(output)!r}, index=False)"
            )
            model = Mock()
            model.invoke.return_value = SimpleNamespace(content=f"```python\n{code}\n```")
            with patch("data_agent.utils.etl_tools.PACKAGE_ROOT", root), patch.object(
                etl, "llm_model", return_value=model
            ):
                result = etl.transform_data_tool.invoke({
                    "file_path": "data/extract/data.csv",
                    "storage_path": "data/transform",
                    "output_format": "csv",
                    "user_question": "filter for bulbasaur",
                })
            self.assertEqual(pd.read_csv(output)["name"].tolist(), ["bulbasaur"])
            prompt = model.invoke.call_args.args[0]
            self.assertIn(str(source), prompt)
            self.assertIn(str(output), prompt)
            self.assertIn(str(output), result)

    def test_execution_failure_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.csv"
            source.write_text("name\nbulbasaur\n")
            model = Mock()
            model.invoke.return_value = SimpleNamespace(content="raise ValueError('bad transform')")
            with patch.object(etl, "llm_model", return_value=model):
                result = etl.transform_data_tool.invoke({
                    "file_path": str(source),
                    "storage_path": str(Path(directory) / "output"),
                    "output_format": "csv",
                    "user_question": "transform",
                })
            self.assertIn("bad transform", result)
            self.assertNotIn("successfully", result)

    def test_missing_output_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.csv"
            source.write_text("name\nbulbasaur\n")
            model = Mock()
            model.invoke.return_value = SimpleNamespace(content="pass")
            with patch.object(etl, "llm_model", return_value=model):
                result = etl.transform_data_tool.invoke({
                    "file_path": str(source),
                    "storage_path": str(Path(directory) / "output"),
                    "output_format": "csv",
                    "user_question": "transform",
                })
            self.assertIn("output file was not created", result)


if __name__ == "__main__":
    unittest.main()
