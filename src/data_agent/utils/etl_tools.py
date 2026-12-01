import os
from pathlib import Path

import requests
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def resolve_data_path(path: str) -> Path:
    """Resolve ETL paths relative to the data_agent package."""
    return PACKAGE_ROOT / path


class ETLTools:
    def __init__(self):
        pass

    @staticmethod
    def extract_data(url: str, storage_path: str, format: str) -> str:
        """Extract JSON data from an API and save it in the selected output format.

        Args:
            url (str): The URL of the API source to extract data from
            storage_path (str): The path to the storage destination
            format (str): The output format ("json", "csv", or "parquet")

        Returns:
            str: A message indicating the result of the data extraction
        """
        if format not in {"json", "csv", "parquet"}:
            return f"Unsupported format: {format}"

        storage_path = str(resolve_data_path(storage_path))
        try:
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()
            filename = os.path.join(storage_path, f"data.{format}")

            os.makedirs(storage_path, exist_ok=True)
            df = pd.json_normalize(data)

            if format == "json":
                df.to_json(filename, orient="records", lines=True)
            elif format == "parquet":
                df.to_parquet(filename, index=False)
            elif format == "csv":
                df.to_csv(filename, index=False)
            return f"Data extracted from {filename} at {url}"
        except (requests.RequestException, OSError, ValueError, ImportError) as e:
            return f"Failed to extract data from {url} to {storage_path}: {e}"

    @staticmethod
    def transform_load_context(file_path: str) -> str:
        """Read a sample from the specified input file.

        Args:
            file_path (str): Input path, relative to the data_agent package or absolute.

        Returns:
            str: A string representation of the first three rows.
        """

        file_path = str(resolve_data_path(file_path))
        file_extension = os.path.splitext(file_path)[1].lower()
        if file_extension == ".json":
            df = pd.read_json(file_path, lines=True)
        elif file_extension == ".csv":
            df = pd.read_csv(file_path)
        elif file_extension == ".parquet":
            df = pd.read_parquet(file_path)
        else:
            raise ValueError(f"Unsupported file extension: {file_extension}")

        context_data = str(df.head(3))

        return context_data

    def execute_code(self, code: str):
        """
        This tool executes the provided code and returns the output.

        Args:
            code (str): The code to be executed.
        Returns:
            str: The output of the executed code or an error message if execution fails.
        """

        try:
            exec(code)
            return "Code executed successfully."
        except Exception as e:
            return f"Failed to execute code: {e}"


if __name__ == "__main__":
    obj = ETLTools()
    print(obj.extract_data("https://pokeapi.co/api/v2/pokemon", "data/storage", "json"))
