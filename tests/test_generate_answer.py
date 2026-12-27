import os
import unittest
from unittest.mock import patch

from langchain.messages import AIMessage, HumanMessage

with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
    from src.utils import nodes

from src.utils.objects import Analyst


class GenerateAnswerTests(unittest.TestCase):
    @patch.object(nodes, "llm")
    def test_uses_answer_prompt_with_analyst_and_context(self, llm):
        analyst = Analyst(
            name="Alex", affiliation="Swim Club", role="Coach", description="Swimming technique"
        )
        question = HumanMessage(content="How can I improve my swimming?")
        context = ["A source about swimming technique."]

        for value in (analyst, analyst.model_dump()):
            with self.subTest(analyst_type=type(value).__name__):
                llm.invoke.return_value = AIMessage(content="Practice your technique.")
                result = nodes.generate_answer(
                    {"analyst": value, "messages": [question], "context": context}
                )
                messages = llm.invoke.call_args.args[0]
                self.assertIn("You are an expert", messages[0].content)
                self.assertIn(analyst.persona, messages[0].content)
                self.assertIn(context[0], messages[0].content)
                self.assertEqual(messages[1], question)
                self.assertEqual(result["messages"][0].name, "expert")


if __name__ == "__main__":
    unittest.main()
