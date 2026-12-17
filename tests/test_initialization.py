import unittest

import jax
from jax import numpy as jnp

from automcmc import autohmc

from nrpt import initialization, toy_examples


class TestInitialization(unittest.TestCase):

    def test_invalid_init_params_crash(self):
        model, model_args, model_kwargs = toy_examples.toy_unid_example()
        kernel = autohmc.AutoMALA(model)
        key_1, key_2 = jax.random.split(jax.random.key(123))

        # check non-broadcasted init params are caught
        init_params = {'p1': jnp.float32(-1), 'p2': jnp.float32(1)}
        with self.assertRaises(AssertionError):
            initialization.PT(
                kernel,
                rng_key = key_1,
                init_params = init_params,
                model_args=model_args,
                model_kwargs=model_kwargs
            )

        # check non-finite init params are caught
        init_params = {
            'p1': jnp.repeat(-1, 10), 'p2': jnp.repeat(jnp.nan, 10)
        }
        with self.assertRaises(AssertionError):
            initialization.PT(
                kernel,
                rng_key = key_2,
                init_params = init_params,
                model_args=model_args,
                model_kwargs=model_kwargs
            )


    def test_initial_schedule(self):
        model, model_args, model_kwargs = toy_examples.toy_unid_example()
        key_1, key_2 = jax.random.split(jax.random.key(123))

        # try passing broken initial schedule
        kernel = autohmc.AutoMALA(model)
        with self.assertRaises(AssertionError):
            initialization.PT(
                kernel,
                rng_key = key_1,
                model_args=model_args,
                model_kwargs=model_kwargs,
                initial_schedule=jnp.arange(75)
            )

        # check log-linear property
        kernel = autohmc.AutoMALA(model)
        pt_sampler = initialization.PT(
            kernel,
            rng_key = key_2,
            model_args=model_args,
            model_kwargs=model_kwargs,
            initial_schedule="log"
        )
        inv_temp_schedule = pt_sampler.pt_state.replica_states.inv_temp
        self.assertAlmostEqual(
            jnp.diff(jnp.log2(inv_temp_schedule[1:])).var(),
            0
        )


if __name__ == '__main__':
    unittest.main()
