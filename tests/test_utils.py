import unittest

import jax
from jax import random, numpy as jnp

from automcmc import autohmc, selectors

from nrpt import initialization, sampling, toy_examples, utils

class TestInterpolation(unittest.TestCase):

    def test_replica_extraction_and_update(self):
        model, model_args, model_kwargs = toy_examples.toy_conjugate_normal()
        kernel = autohmc.AutoMALA(
            model,
            selector=selectors.DeterministicSymmetricSelector()
        )
        pt_sampler = initialization.PT(
            kernel,
            rng_key = random.key(1),
            n_replicas = 3,
            n_refresh = 1,
            collect_samples = False,
            model_args=model_args,
            model_kwargs=model_kwargs
        )
        pt_sampler = sampling.run(pt_sampler)
        replica_states = pt_sampler.pt_state.replica_states

        # basic check that we can use when n_refresh == 1
        self.assertEqual(
            replica_states.counters.n_samples, 2**(pt_sampler.n_rounds+1) - 2
        )
        self.assertEqual(replica_states.counters.round_step, 0)

        # check that non-mapped field is kept intact on extraction
        ref_replica_idx = pt_sampler.pt_state.chain_to_replica_idx[0]
        ref_replica_state = utils.extract_replica_state(
            replica_states, ref_replica_idx
        )
        self.assertIs(replica_states.counters, ref_replica_state.counters)

        # extracting, leaving the replica state unchanged, and then updating
        # should leave the collection unchanged
        new_replica_states = utils.update_replica_state(
            replica_states, ref_replica_state, ref_replica_idx
        )
        self.assertTrue(
            jax.tree.all(
                jax.tree.map(jnp.allclose, replica_states, new_replica_states)
            )
        )

        # changes to the replica state are propagated to the collection
        self.assertEqual(ref_replica_state.inv_temp, 0)
        self.assertEqual(replica_states.inv_temp[ref_replica_idx], 0)
        ref_replica_state = ref_replica_state.replace(
            inv_temp=jnp.array(-1, dtype=ref_replica_state.inv_temp.dtype)
        )
        replica_states = utils.update_replica_state(
            replica_states, ref_replica_state, ref_replica_idx
        )
        self.assertEqual(replica_states.inv_temp[ref_replica_idx], -1)


if __name__ == '__main__':
    unittest.main()
