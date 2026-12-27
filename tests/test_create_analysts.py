import os
import unittest
from unittest.mock import patch

with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
    from src.utils import nodes

from src.utils.objects import Analyst, Perspectives


class CreateAnalystsTests(unittest.TestCase):
    @patch.object(nodes, "llm")
    def test_limits_model_output(self, llm):
        analysts = [
            Analyst(name=f"Analyst {i}", affiliation="Test", role="Researcher", description="Swimming")
            for i in range(5)
        ]
        llm.with_structured_output.return_value.invoke.return_value = Perspectives(analysts=analysts)

        for limit in (0, 1, 3, 5, 6):
            with self.subTest(limit=limit):
                result = nodes.create_analysts({"topic": "swimming", "max_analysts": limit})
                self.assertEqual(result["analysts"], analysts[:limit])

    @patch.object(nodes, "llm")
    def test_rejects_invalid_limit_before_calling_model(self, llm):
        for limit in (-1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                nodes.create_analysts({"topic": "swimming", "max_analysts": limit})
        llm.with_structured_output.assert_not_called()


if __name__ == "__main__":
    unittest.main()
