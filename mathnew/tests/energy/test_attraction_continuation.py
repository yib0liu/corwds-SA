"""Concurrent orchestration must not launch the same staged solve twice."""
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import patch

from mathnew.scripts.run_attraction_continuation import run


class TestAttractionContinuation(unittest.TestCase):
    def test_failed_stage_stops_pipeline_and_returns_failure(self):
        for code, norm, expected in [(-11,None,139),(2,None,2),(0,1.,1),(0,1e-7,0)]:
            with self.subTest(code=code,norm=norm), tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                command=root/'command.json'
                command.write_text(json.dumps(['python','-m','example']))
                args=SimpleNamespace(output=root/'case',command=command,
                    source=root/'source.npz',metric='agent-block',max_iterations=10,
                    weights=[.001,.01])
                def child(current,**kwargs):
                    output=Path(current[current.index('--output')+1])
                    if norm is not None:
                        (output/'results.json').write_text(json.dumps(dict(
                            history=[dict(gradient_norm=norm)],relative_gradient_norm=norm,
                            status='converged' if norm<=1e-6 else 'max_iterations',
                            seconds=1.,iterations=1,trials=1)))
                    return SimpleNamespace(returncode=code)
                with patch('mathnew.scripts.run_attraction_continuation.subprocess.run',side_effect=child) as child_run:
                    self.assertEqual(run(args),expected)
                result=json.loads((args.output/'continuation.json').read_text())
                self.assertEqual(child_run.call_count,2 if expected==0 else 1)
                self.assertEqual(result['complete'],expected==0)
                if code<0:self.assertEqual(result['stages'][0]['terminating_signal'],'SIGSEGV')

    def test_duplicate_executor_is_rejected_and_lock_is_released(self):
        with tempfile.TemporaryDirectory() as directory:
            args=SimpleNamespace(output=Path(directory)/'case')
            def stages(_):
                with self.assertRaisesRegex(RuntimeError,'already running'):
                    run(args)
                return 'completed'
            with patch('mathnew.scripts.run_attraction_continuation.run_stages',side_effect=stages) as solve:
                self.assertEqual(run(args),'completed')
                self.assertEqual(solve.call_count,1)
            with patch('mathnew.scripts.run_attraction_continuation.run_stages',return_value='next'):
                self.assertEqual(run(args),'next')


if __name__=='__main__':unittest.main()
