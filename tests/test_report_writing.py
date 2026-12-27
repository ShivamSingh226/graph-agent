import os
import unittest
from unittest.mock import patch

from langchain.messages import AIMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
    from src.utils import nodes

from src.utils.states import ResearchGraphState


class ReportWritingTests(unittest.TestCase):
    @patch.object(nodes, "llm")
    def test_writes_and_assembles_report_from_sections(self, llm):
        def respond(messages):
            self.assertIsInstance(messages[0], SystemMessage)
            self.assertIn("swimming", messages[0].content)
            self.assertIn("First memo", messages[0].content)
            self.assertIn("Second memo", messages[0].content)
            request = messages[1].content
            if "introduction" in request:
                return AIMessage(content="Introduction")
            if "conclusion" in request:
                return AIMessage(content="Conclusion")
            return AIMessage(content="## Insights\n\ninteresting findings\n\n## Sources\nhttps://example.com")

        llm.invoke.side_effect = respond
        builder = StateGraph(ResearchGraphState)
        builder.add_node("write_report", nodes.write_report)
        builder.add_node("write_introduction", nodes.write_introduction)
        builder.add_node("write_conclusion", nodes.write_conclusion)
        builder.add_node("finalize_report", nodes.finalize_report)
        for node in ("write_report", "write_introduction", "write_conclusion"):
            builder.add_edge(START, node)
        builder.add_edge(["write_report", "write_introduction", "write_conclusion"], "finalize_report")
        builder.add_edge("finalize_report", END)

        result = builder.compile().invoke({"topic": "swimming", "sections": ["First memo", "Second memo"]})

        self.assertEqual(
            result["final_report"],
            "Introduction\n\n---\n\ninteresting findings\n\n---\n\n"
            "Conclusion\n\n## Sources\nhttps://example.com",
        )


if __name__ == "__main__":
    unittest.main()
