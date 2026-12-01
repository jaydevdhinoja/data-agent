import os
import unittest
from unittest.mock import patch

from langchain.messages import HumanMessage

from data_agent.utils.pick_llm import llm_model


class LlmModelTests(unittest.TestCase):
    def test_request_uses_provider_default_temperature_for_every_tier(self):
        for tier in ("low", "mid", "high"):
            with self.subTest(tier=tier):
                with patch.dict(
                    os.environ,
                    {
                        "OPENAI_API_KEY": "test-key",
                        f"DATA_AGENT_LLM_{tier.upper()}": "gpt-4o",
                    },
                ):
                    model = llm_model(tier)
                    payload = model._get_request_payload([HumanMessage(content="test")])
                self.assertEqual(payload["model"], "gpt-4o")
                self.assertNotIn("temperature", payload)


if __name__ == "__main__":
    unittest.main()
