"""Checkpoint continuation must not reset targets or the gradient reference."""
from pathlib import Path
import json,tempfile,unittest
import numpy as np
from mathnew.scripts.interaction_checkpoint import load_checkpoint, load_warm_start


class TestInteractionCheckpoint(unittest.TestCase):
    def test_warm_start_preserves_original_targets_and_start_controls(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'curves.npz'
            initial=np.array([[1.,2.,3.]])
            final=np.array([[1.,4.,5.]])
            targets=np.array([[8.,9.]]);centers=np.array([[0.,0.]])
            np.savez(path,initial=initial,final=final,targets=targets,centers=centers)
            free=np.array([[False,True,True]])
            np.testing.assert_array_equal(load_warm_start(path,initial,targets,centers,free),final.ravel())
            with self.assertRaises(AssertionError):
                load_warm_start(path,initial,final[:,-2:],centers,free)

    def test_original_targets_model_and_fixed_coordinates_are_enforced(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);initial=np.array([[1.,2.,3.]])
            targets=np.array([[8.,9.]]);centers=np.array([[0.,0.]])
            model=dict(settings=dict(t1=40.),weights=[1.,100.,1.,1.],
                       attraction_settings=dict(pairs=[(0,1)],times=[10.,20.],maximum_distance=2.))
            free=np.array([[False,True,True]])
            (root/'initialization.json').write_text(json.dumps(model))
            np.savez(root/'initialization.npz',centers=centers)
            checkpoint=root/'checkpoint.npz'
            def save(parameters):
                np.savez(checkpoint,parameters=np.array(parameters),initial=initial,targets=targets,
                         reference_gradient_norm=1234.,accepted_steps=300)
            save([1.,4.,5.])
            x,ref,count=load_checkpoint(checkpoint,initial,targets,centers,model,free)
            np.testing.assert_array_equal(x,[1.,4.,5.]);self.assertEqual(ref,1234.);self.assertEqual(count,300)
            with self.assertRaises(AssertionError):load_checkpoint(checkpoint,initial,targets+1,centers,model,free)
            with self.assertRaisesRegex(ValueError,'weights'):
                load_checkpoint(checkpoint,initial,targets,centers,dict(model,weights=[1.,1.,1.,1.]),free)
            with self.assertRaisesRegex(ValueError,'attraction_settings'):
                load_checkpoint(checkpoint,initial,targets,centers,
                    dict(model,attraction_settings=dict(model['attraction_settings'],pairs=[(0,2)])),free)
            save([2.,4.,5.])
            with self.assertRaises(AssertionError):load_checkpoint(checkpoint,initial,targets,centers,model,free)


if __name__=='__main__':unittest.main()
