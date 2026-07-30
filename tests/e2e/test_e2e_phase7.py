"""Graph-level Phase 7 test using fakes at external boundaries."""
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import graph as graph_module


class TestPhase7GraphExecution(unittest.TestCase):

    def test_graph_reaches_end_with_a_structured_research_result(self):
        def data_agent(_state):
            return {"raw_data": {"company": {"ticker": "TSLA"}}, "documents": ["document"]}

        def research_agent(_state):
            return {
                "research_result": {
                    "ticker": "TSLA",
                    "findings_count": 1,
                    "findings": [{"summary": "Evidence-based finding", "citations_count": 1}],
                }
            }

        def empty_result(key, value=None):
            return lambda _state: {key: {} if value is None else value}

        with (
            patch.object(graph_module, "data_agent", data_agent),
            patch.object(graph_module, "research_agent", research_agent),
            patch.object(graph_module, "quant_agent", empty_result("quant_result")),
            patch.object(graph_module, "sentiment_agent", empty_result("sentiment_result")),
            patch.object(graph_module, "macro_agent", empty_result("macro_result")),
            patch.object(graph_module, "pd_agent", empty_result("pd_result")),
            patch.object(graph_module, "synthesis_agent", empty_result("synthesized_risk")),
            patch.object(graph_module, "conflict_agent", empty_result("conflict_detected", False)),
            patch.object(graph_module, "memo_agent", empty_result("memo")),
            patch.object(graph_module, "human_review_agent", empty_result("analyst_feedback")),
        ):
            result = graph_module.build_graph().invoke({"company_name": "tesla"})

        self.assertEqual(result["research_result"]["ticker"], "TSLA")
        self.assertEqual(result["research_result"]["findings_count"], 1)
        self.assertEqual(result["research_result"]["findings"][0]["citations_count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
