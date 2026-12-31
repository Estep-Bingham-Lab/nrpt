import unittest

from functools import partial

import scipy

import jax
from jax import random
from jax import numpy as jnp

import numpyro

from automcmc import tempering, preconditioning, slicer, selectors, autohmc

from nrpt import initialization, sampling, statistics, toy_examples

class TestToyExamples(unittest.TestCase):

    def test_mrna(self):
        rng_key = random.key(1)
        n_rounds = 14
        n_kept = 128
        thinning = 2**n_rounds // n_kept
        true_barrier = 6.1 # long run
        true_logZ = -370.0 # long run
        model, model_args, model_kwargs = toy_examples.mrna()
        all_selectors = ( # vectorization friendly selectors
            selectors.DeterministicSymmetricSelector(
                p_lo=0.5, p_hi=0.95, max_n_iter=1
            ),
            selectors.DualAveragingSelector()
        )
        for sel in all_selectors:
            with self.subTest(sel=sel):
                n_refresh = (
                    4 if isinstance(sel, selectors.DualAveragingSelector)
                    else 2
                )
                rng_key, run_key = jax.random.split(rng_key)
                kernel = autohmc.AutoHMC(model, selector = sel)
                pt_sampler = initialization.PT(
                    kernel,
                    rng_key = run_key,
                    n_rounds = n_rounds,
                    n_replicas = 15,
                    n_refresh = n_refresh,
                    collect_samples = thinning,
                    model_args=model_args,
                    model_kwargs=model_kwargs
                )
                pt_sampler = sampling.run(pt_sampler)
                samples = pt_sampler.pt_state.samples
                res = numpyro.diagnostics.summary(samples, group_by_chain=False)
                min_ess = min(v['n_eff'] for v in res.values())
                max_rhat = max(v['r_hat'] for v in res.values())
                print(f'max(rhat) = {max_rhat}')
                print(f'min(ess) = {min_ess}')
                self.assertLess(max_rhat, 1.1)
                self.assertGreater(min_ess, 32)

                # check barrier and logz estimates
                total_barrier = sampling.total_barrier(
                    pt_sampler.pt_state.stats.barrier_fit
                )
                self.assertAlmostEqual(
                    total_barrier, true_barrier, delta=0.05*true_barrier
                )
                logZ = pt_sampler.pt_state.stats.logZ_fit.y[-1]
                self.assertAlmostEqual(logZ, true_logZ, delta=0.05*abs(true_logZ))

                # check beta and delta have the same marginal distribution by
                # comparing moments (2 sample KS is too sensitive)
                abs_avg_mean = 0.5*abs(res['ldelta']['mean'] + res['lbeta']['mean'])
                abs_avg_std = 0.5*abs(res['ldelta']['std'] + res['lbeta']['std'])
                self.assertAlmostEqual(
                    res['ldelta']['mean'], res['lbeta']['mean'], delta=0.2*abs_avg_mean
                )
                self.assertAlmostEqual(
                    res['ldelta']['std'], res['lbeta']['std'], delta=0.2*abs_avg_std
                )

                # check step sizes are roughly decreasing
                chain_to_replica_idx = pt_sampler.pt_state.chain_to_replica_idx
                replica_states = pt_sampler.pt_state.replica_states
                base_step_sizes = replica_states.base_step_size[chain_to_replica_idx]
                self.assertGreater((jnp.diff(base_step_sizes) < 0).mean(), 0.8)



    def test_toy_unid(self):
        print() # fix pt table print
        rng_key = random.key(123)

        ## Unidentifiable
        n_heads, n_flips = 50000,100000
        model, model_args, model_kwargs = toy_examples.toy_unid_example(n_heads, n_flips)
        true_barrier = 3.25 # long run
        init_params = None
        kernel_kwargs = dict(
            preconditioner = preconditioning.IdentityDiagonalPreconditioner(),
        )
        kernel_model = slicer.HitAndRunSliceSampler(model, **kernel_kwargs)
        logprior_and_loglik = partial(
            tempering.model_logprior_and_loglik,
            model,
            model_args,
            model_kwargs
        )
        kernel_no_model = slicer.HitAndRunSliceSampler(
            model,
            logprior_and_loglik=logprior_and_loglik,
            **kernel_kwargs
        )
        for kernel in (kernel_model, kernel_no_model):
            # build PT
            pt_sampler = initialization.PT(
                kernel,
                rng_key,
                n_refresh=1,
                init_params=init_params,
                model_args=model_args,
                model_kwargs=model_kwargs
            )

            # check init_params were used the second time
            if init_params is not None:
                self.assertTrue(
                    jax.tree.all(
                        jax.tree.map(
                            jnp.allclose,
                            getattr(
                                pt_sampler.pt_state.replica_states,
                                kernel.sample_field
                            ),
                            init_params
                        )
                    )
                )

            # run
            pt_sampler = sampling.run(pt_sampler)
            pt_state = pt_sampler.pt_state

            # check loglik ac1 are in the correct range
            # (only true when estimator has stabilized)
            ll_acs = statistics.loglik_autocors(pt_state)
            self.assertTrue(jnp.all(jnp.logical_and(ll_acs >= -1, ll_acs <= 1)))

            # check logZ and barrier estimates
            logZ = pt_state.stats.logZ_fit.y[-1]
            true_logZ = toy_examples.toy_unid_exact_logZ(n_flips, n_heads, 1)
            self.assertTrue(
                jnp.isclose(logZ, true_logZ, rtol=0.25),
                f"logZ={logZ} but true_logZ={true_logZ}"
            )
            total_barrier = sampling.total_barrier(pt_state.stats.barrier_fit)
            self.assertTrue(jnp.isclose(total_barrier, true_barrier, rtol=0.2))

            # check base step size roughly decreases with inv_temp by checking
            # the endpoints are ordered
            step_size_ref = pt_state.replica_states.base_step_size[
                pt_state.chain_to_replica_idx[0]
            ]
            step_size_target = pt_state.replica_states.base_step_size[
                pt_state.chain_to_replica_idx[-1]
            ]
            self.assertGreater(step_size_ref, step_size_target)

            # check samples
            samples = pt_state.samples
            total_samples = sampling.n_scans_in_round(pt_sampler.n_rounds)
            self.assertTrue(
                jax.tree.all(
                    jax.tree.map(lambda x: x.shape[0] == total_samples, samples)
                )
            )

            if kernel is kernel_model:
                # samples['p'] is available only when model because of non-trivial
                # kernel.postprocess_fn to re-constrain samples and compute deterministics
                self.assertTrue(jnp.all(samples['p'] == samples['p1']*samples['p2']))
                self.assertTrue(jnp.allclose(0.5, samples['p'], rtol=0.1))

            # update init_params
            n_replicas = len(pt_state.chain_to_replica_idx)
            replica_at_target_idx = pt_state.chain_to_replica_idx[-1]
            init_params = jax.tree.map(
                lambda u: jnp.repeat(
                    u[jnp.newaxis, replica_at_target_idx], n_replicas, axis=0
                ),
                pt_state.replica_states.x
            )


if __name__ == '__main__':
    unittest.main()
