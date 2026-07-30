"""Runner that sets env vars before test modules are imported."""
import os
import sys
import unittest

os.environ["RUN_E2E_TESTS"] = "true"
os.environ["RUN_DOCUMENT_INTEGRATION_TESTS"] = "true"

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

if __name__ == "__main__":
    level = sys.argv[1] if len(sys.argv) > 1 else "all"

    if level == "e2e":
        from tests.e2e.test_e2e_phase5 import TestE2EDocumentPipeline, TestE2EDataAgentIntegration
        suite = unittest.TestLoader().loadTestsFromTestCase(TestE2EDocumentPipeline)
        suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestE2EDataAgentIntegration))
    elif level == "integration":
        from tests.integration.test_integration_phase5 import (
            TestStorageLayout, TestMetadataCorrectness, TestDeduplication, TestErrorHandling
        )
        suite = unittest.TestSuite()
        for cls in (TestStorageLayout, TestMetadataCorrectness, TestDeduplication, TestErrorHandling):
            suite.addTests(unittest.TestLoader().loadTestsFromTestCase(cls))
    else:
        suite = unittest.TestLoader().discover("tests", pattern="test_*.py")

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
