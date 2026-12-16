"""Exact restrictions of the coupled pair energy, with fixed-agent positions cached."""

import numpy as np
from scipy import sparse

from mathnew._cpp import energy, reparam_curve


class PairBlocks:
    """Evaluate a moving subset while retaining all its pair interactions.

    Control rows have length 2*n_g+n_d. The full initial state must be checked
    by the full objective. After accepting a subset update, call update before
    evaluating another subset. Fixed-fixed interactions are constant and omitted.
    """

    def __init__(self, controls, *, t1, samples, n_g, n_d, k_g=5,
                 minimum_distance=.6, activation_distance=.25):
        if samples < 2:
            raise ValueError('Expected at least two pair time samples')
        if (not np.isfinite(minimum_distance) or minimum_distance <= 0. or
                not np.isfinite(activation_distance) or activation_distance <= 0.):
            raise ValueError('Pair distances must be finite and positive')
        self.n_g, self.n_d, self.k_g = n_g, n_d, k_g
        self.dimension = 2*n_g+n_d
        self.config = dict(t1=t1, samples=samples, n_g=n_g, n_d=n_d, k_g=k_g,
                           minimum_distance=minimum_distance,
                           activation_distance=activation_distance)
        self.ccd_config = {k: v for k, v in self.config.items() if k != 'activation_distance'}
        controls = np.asarray(controls)
        if controls.ndim != 2 or controls.shape[1] != self.dimension or len(controls) == 0:
            raise ValueError('Expected controls (agents, 2*n_g+n_d), with at least one agent')
        self.times = t1*(np.arange(samples, dtype=float)/(samples-1))
        self.positions = np.array([self.position(row) for row in controls])

    def position(self, row):
        """Positions at the collision energy's common physical-time nodes."""
        return reparam_curve.evaluate(
            self.times, np.ascontiguousarray(row[:2*self.n_g].reshape(self.n_g, 2)),
            np.ascontiguousarray(row[2*self.n_g:]), self.config['t1'],
            n_g=self.n_g, n_d=self.n_d, k_g=self.k_g)[0]

    def _selection(self, agents, controls):
        agents = np.asarray(agents)
        if (agents.ndim != 1 or len(agents) == 0 or not np.issubdtype(agents.dtype, np.integer) or
                len(agents) != len(np.unique(agents)) or
                np.any(agents < 0) or np.any(agents >= len(self.positions))):
            raise ValueError('Expected distinct valid agent indices')
        if np.shape(controls) != (len(agents), self.dimension):
            raise ValueError('Expected one complete control row per selected agent')
        return agents

    def evaluate(self, agents, controls, derivative_order=2):
        """Return subset-dependent E, gradient and dense subset Hessian.

        Gradients use the requested agent order. Cross-agent Hessian blocks are
        retained. Unrequested derivatives are None. No autograd is used.
        """
        agents = self._selection(agents, controls)
        if derivative_order not in (0, 1, 2):
            raise ValueError('Expected derivative_order 0, 1 or 2')
        positions = self.positions.copy()
        for agent, row in zip(agents, controls):
            positions[agent] = self.position(row)
        D, size = self.dimension, len(agents)
        value = 0.
        gradient = np.zeros(size*D) if derivative_order else None
        hessian = np.zeros((size*D, size*D)) if derivative_order == 2 else None
        for block, (agent, row) in enumerate(zip(agents, controls)):
            e, g, h = energy.pair_collision_block_energy(
                np.ascontiguousarray(row[:2*self.n_g].reshape(self.n_g, 2)),
                np.ascontiguousarray(row[2*self.n_g:]),
                np.delete(positions, agent, axis=0).copy(),
                derivative_order=derivative_order, **self.config)
            value += e
            selected = slice(block*D, (block+1)*D)
            if derivative_order:
                gradient[selected] = g
            if derivative_order == 2:
                hessian[selected, selected] = h
        if size > 1:
            internal_e, _, internal_h = energy.pair_collision_energy(
                np.ascontiguousarray(controls),
                derivative_order=2 if derivative_order == 2 else 0, **self.config)
            # Each moving-moving pair was counted twice in value. Its gradient
            # in either agent and each diagonal Hessian block were counted once.
            value -= internal_e
            if derivative_order == 2:
                cross = sparse.csc_matrix(internal_h, shape=hessian.shape).toarray()
                for block in range(size):
                    selected = slice(block*D, (block+1)*D)
                    cross[selected, selected] = 0.
                hessian += cross
        return value, gradient, hessian

    def step_size(self, agents, start, end, *, fraction=.99):
        """Continuous control-step bound at the same collision time nodes."""
        agents = self._selection(agents, start)
        self._selection(agents, end)
        other = np.delete(self.positions, agents, axis=0).copy()
        alpha = 1.
        for row, trial in zip(start, end):
            alpha = min(alpha, energy.pair_collision_block_step_size(
                np.ascontiguousarray(row[:2*self.n_g].reshape(self.n_g, 2)),
                np.ascontiguousarray(row[2*self.n_g:]),
                np.ascontiguousarray(trial[:2*self.n_g].reshape(self.n_g, 2)),
                np.ascontiguousarray(trial[2*self.n_g:]), other,
                fraction=fraction, **self.ccd_config))
        if len(agents) > 1:
            alpha = min(alpha, energy.pair_collision_step_size(
                np.ascontiguousarray(start), np.ascontiguousarray(end),
                fraction=fraction, **self.ccd_config))
        return alpha

    def update(self, agents, controls):
        """Refresh the cache after an accepted update; invalid rows leave it intact."""
        agents = self._selection(agents, controls)
        positions = np.array([self.position(row) for row in controls])
        self.positions[agents] = positions
