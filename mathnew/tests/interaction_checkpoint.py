"""Resume an interaction solve only with the identical physical objective."""
import json
import numpy as np

MODEL_KEYS=('settings','geometry','weights','wall_enabled','pair_weight','pair_settings',
            'attraction_weight','attraction_settings','attraction_groups')


def load_checkpoint(path, initial, targets, centers, model, free):
    prior=json.loads((path.parent/'initialization.json').read_text())
    # JSON stores pair tuples as arrays. Compare the same serialization on both
    # sides; values, weights, groups and time nodes must still match exactly.
    serialized=json.loads(json.dumps(model))
    for key in MODEL_KEYS:
        if prior.get(key)!=serialized.get(key):
            raise ValueError(f'Checkpoint objective differs in {key}')
    with np.load(path.parent/'initialization.npz') as fixture:
        np.testing.assert_array_equal(fixture['centers'],centers)
    with np.load(path) as checkpoint:
        np.testing.assert_array_equal(checkpoint['initial'],initial)
        np.testing.assert_array_equal(checkpoint['targets'],targets)
        parameters=checkpoint['parameters'].copy()
        np.testing.assert_array_equal(parameters[~free.ravel()],initial.ravel()[~free.ravel()])
        reference=float(checkpoint['reference_gradient_norm'])
        if not np.isfinite(reference) or reference<0.:raise ValueError('Invalid original gradient reference')
        return parameters,reference,int(checkpoint['accepted_steps'])


def load_warm_start(path, initial, targets, centers, free):
    """Change only the starting iterate, never targets or fixed controls."""
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved['initial'],initial)
        np.testing.assert_array_equal(saved['targets'],targets)
        np.testing.assert_array_equal(saved['centers'],centers)
        parameters=saved['final'].ravel().copy()
        np.testing.assert_array_equal(parameters[~free.ravel()],initial.ravel()[~free.ravel()])
    return parameters
