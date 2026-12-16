"""Concurrent orchestration must not launch the same staged solve twice."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from mathnew.tests.run_attraction_continuation import run


class TestAttractionContinuation(unittest.TestCase):
    def test_duplicate_executor_is_rejected_and_lock_is_released(self):
        with tempfile.TemporaryDirectory() as directory:
            args=SimpleNamespace(output=Path(directory)/'case')
            def stages(_):
                with self.assertRaisesRegex(RuntimeError,'already running'):
                    run(args)
                return 'completed'
            with patch('mathnew.tests.run_attraction_continuation.run_stages',side_effect=stages) as solve:
                self.assertEqual(run(args),'completed')
                self.assertEqual(solve.call_count,1)
            with patch('mathnew.tests.run_attraction_continuation.run_stages',return_value='next'):
                self.assertEqual(run(args),'next')


if __name__=='__main__':unittest.main()
