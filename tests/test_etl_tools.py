import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests

from data_agent.utils.etl_tools import ETLTools


class ExtractDataTests(unittest.TestCase):
    def setUp(self):
        self.response = Mock()
        self.response.json.return_value = {
            "id": 1,
            "name": "bulbasaur",
            "species": {"name": "bulbasaur"},
        }

    def test_json_response_is_written_as_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "extract"
            with patch("data_agent.utils.etl_tools.requests.get", return_value=self.response):
                result = ETLTools.extract_data("https://example.test", str(destination), "csv")

            output = destination / "data.csv"
            self.assertTrue(output.exists(), result)
            frame = pd.read_csv(output)
            self.assertEqual(frame.loc[0, "name"], "bulbasaur")
            self.assertEqual(frame.loc[0, "species.name"], "bulbasaur")
            self.assertIn(str(output), result)
            self.response.raise_for_status.assert_called_once()

    def test_json_response_is_written_as_json(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("data_agent.utils.etl_tools.requests.get", return_value=self.response):
                result = ETLTools.extract_data("https://example.test", directory, "json")

            output = Path(directory) / "data.json"
            self.assertTrue(output.exists(), result)
            self.assertEqual(pd.read_json(output, lines=True).loc[0, "name"], "bulbasaur")

    def test_relative_output_is_written_under_package_root(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("data_agent.utils.etl_tools.PACKAGE_ROOT", Path(directory)), patch(
                "data_agent.utils.etl_tools.requests.get", return_value=self.response
            ):
                result = ETLTools.extract_data("https://example.test", "data/extract", "csv")
            output = Path(directory) / "data/extract/data.csv"
            self.assertTrue(output.exists(), result)

    def test_parquet_receives_normalized_json(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("data_agent.utils.etl_tools.requests.get", return_value=self.response), patch.object(
                pd.DataFrame, "to_parquet", autospec=True
            ) as write_parquet:
                result = ETLTools.extract_data("https://example.test", directory, "parquet")

            frame, filename = write_parquet.call_args.args
            self.assertEqual(frame.loc[0, "species.name"], "bulbasaur")
            self.assertEqual(filename, str(Path(directory) / "data.parquet"))
            self.assertIn(filename, result)

    def test_http_failure_is_reported(self):
        self.response.raise_for_status.side_effect = requests.HTTPError("bad response")
        with tempfile.TemporaryDirectory() as directory:
            with patch("data_agent.utils.etl_tools.requests.get", return_value=self.response):
                result = ETLTools.extract_data("https://example.test", directory, "csv")
            self.assertIn("bad response", result)
            self.assertFalse((Path(directory) / "data.csv").exists())

    def test_invalid_json_is_reported(self):
        self.response.json.side_effect = ValueError("invalid JSON")
        with tempfile.TemporaryDirectory() as directory:
            with patch("data_agent.utils.etl_tools.requests.get", return_value=self.response):
                result = ETLTools.extract_data("https://example.test", directory, "csv")
            self.assertIn("invalid JSON", result)
            self.assertFalse((Path(directory) / "data.csv").exists())

    def test_unsupported_output_format_is_reported_before_request(self):
        with patch("data_agent.utils.etl_tools.requests.get") as get:
            result = ETLTools.extract_data("https://example.test", "data/extract", "xml")
        self.assertIn("Unsupported format: xml", result)
        get.assert_not_called()


class TransformContextTests(unittest.TestCase):
    def test_reads_relative_csv_from_package_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data/extract/data.csv"
            source.parent.mkdir(parents=True)
            source.write_text("name\nbulbasaur\n")
            with patch("data_agent.utils.etl_tools.PACKAGE_ROOT", root):
                result = ETLTools.transform_load_context("data/extract/data.csv")
            self.assertIn("bulbasaur", result)

    def test_reads_absolute_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "data.csv"
            source.write_text("name\nbulbasaur\n")
            self.assertIn("bulbasaur", ETLTools.transform_load_context(str(source)))

    def test_missing_source_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("data_agent.utils.etl_tools.PACKAGE_ROOT", Path(directory)):
                with self.assertRaises(FileNotFoundError):
                    ETLTools.transform_load_context("data/extract/missing.csv")


if __name__ == "__main__":
    unittest.main()
