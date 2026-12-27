import os
import unittest
from unittest.mock import patch

from langchain.messages import HumanMessage

with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
    from src.utils import nodes

from src.utils.objects import SearchQuery


class SearchWebTests(unittest.TestCase):
    @patch.object(nodes, "TavilySearch")
    @patch.object(nodes, "llm")
    def test_search_nodes_pass_generated_query_to_tavily(self, llm, tavily_search):
        llm.with_structured_output.return_value.invoke.return_value = SearchQuery(query="swimming")
        tavily_search.return_value.invoke.return_value = {
            "results": [{"url": "https://example.com", "content": "Swimming information"}]
        }

        for search in (nodes.search_web, nodes.search_web2):
            with self.subTest(search=search.__name__):
                result = search({"messages": [HumanMessage(content="Tell me about swimming")]})
                tavily_search.return_value.invoke.assert_called_with({"query": "swimming"})
                self.assertEqual(
                    result["context"],
                    ['<Document href="https://example.com">\nSwimming information\n</Document>'],
                )


if __name__ == "__main__":
    unittest.main()
