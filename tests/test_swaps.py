import unittest
from functools import partial
from collections.abc import Mapping, Iterable

import jax
from jax import random
from jax import numpy as jnp

from automcmc import automcmc
from automcmc import autohmc

from nrpt import initialization
from nrpt import sampling
from nrpt import swaps
from nrpt import toy_examples
from nrpt import utils

# trivial kernel
class NoneExplorer(automcmc.AutoMCMC):
    def sample_single_chain(self, state, *args, **kwargs):
        return state


def build_test_pt_sampler(
        run_key,
        n_rounds,
        n_replicas,
    ):
    kernel = NoneExplorer(
        potential_fn=lambda x: jnp.zeros_like(x, shape=())
    )
    init_params = jnp.zeros(n_replicas)
    return initialization.PT(
        kernel,
        run_key,
        n_rounds=n_rounds,
        n_replicas=n_replicas,
        init_params=init_params,
        collect_samples=False
    )


def check_maps_inv_temps(pt_state):
    a = replica_chain_maps_agree(
        pt_state.replica_to_chain_idx, pt_state.chain_to_replica_idx
    )
    b = chain_to_replica_map_sorts_inv_temps(
        pt_state.replica_states.inv_temp, pt_state.chain_to_replica_idx
    )
    return a and b

def replica_chain_maps_agree(replica_to_chain_idx, chain_to_replica_idx):
    return jnp.all(
        replica_to_chain_idx[chain_to_replica_idx] ==
        jnp.arange(len(replica_to_chain_idx))
    )

def chain_to_replica_map_sorts_inv_temps(inv_temps, chain_to_replica_idx):
    return utils.is_increasing(inv_temps[chain_to_replica_idx])


def kinetic_energy_all(kernel, replica_states):
    in_axes = automcmc.in_axes_builder(replica_states)
    return jax.vmap(
        kernel.kinetic_energy_fn,
        in_axes=(in_axes,),
        # out_axes=in_axes
    )(replica_states)

def refresh_all_precond_state(kernel, replica_states):
    in_axes = automcmc.in_axes_builder(replica_states)
    return jax.vmap(
        partial(automcmc.AutoMCMC.refresh_aux_vars, kernel),
        in_axes=(in_axes,),
        out_axes=in_axes
    )(replica_states)

def update_all_log_densities(kernel, replica_states):
    in_axes = automcmc.in_axes_builder(replica_states)
    return jax.vmap(
        kernel.update_log_densities,
        in_axes=(in_axes,),
        out_axes=in_axes
    )(replica_states)

# note: fields with `None` values (like inv_temp here)
# are dropped, so as long as both states have `None`s
# at the same positions this returns `True`.
def compare_mappings(
        s1: Mapping,
        s2: Mapping,
        except_fields: Iterable | None = None,
        **allclose_kwargs
    ) -> bool:
    p_allclose = partial(jnp.allclose, **allclose_kwargs)
    if except_fields is not None:
        except_fields = frozenset(except_fields)
        s1 = {k: v for k, v in s1.items() if k not in except_fields}
        s2 = {k: v for k, v in s2.items() if k not in except_fields}

    s_eq = jax.tree.map(p_allclose, s1, s2)
    if jax.tree.all(s_eq):
        return True

    for k,v in s_eq.items():
        if (v is not None) and (not v):
            print(f"Difference in field {k}:")
            print(f"s1[{k}]: {s1[k]}")
            print(f"s2[{k}]: {s2[k]}")

    return False


class TestSwaps(unittest.TestCase):

    def test_swaps(self):
        rng_key = random.key(1)

        #######################################################################
        ## check predictable patterns for swaps that are always accepted
        #######################################################################

        # use the trivial kernel together with a constant potential so that all
        # swaps are always accepted

        # check 1 round gives even(odd(initial state))
        n_replicas = 10
        n_rounds = 1
        rng_key, run_key = random.split(rng_key)
        pt_sampler = build_test_pt_sampler(run_key, n_rounds, n_replicas)
        init_chain_to_replica_idx = pt_sampler.pt_state.chain_to_replica_idx
        pt_sampler = sampling.run(pt_sampler)
        pt_state = pt_sampler.pt_state
        self.assertEqual(pt_state.stats.round_idx, 2)
        self.assertEqual(pt_state.stats.scan_idx, 1)
        self.assertTrue(check_maps_inv_temps(pt_state))
        self.assertTrue(jnp.all(
            pt_state.chain_to_replica_idx ==
            init_chain_to_replica_idx[
                pt_sampler.swap_group_actions[1][pt_sampler.swap_group_actions[0]]
            ]
        ))

        # check `n_replicas` scans reverse the initial permutation
        # 2 rounds == 2+4=6 scans ==> reverse init array
        n_replicas = 6
        n_rounds = 2
        rng_key, run_key = random.split(rng_key)
        pt_sampler = build_test_pt_sampler(run_key, n_rounds, n_replicas)
        init_chain_to_replica_idx = pt_sampler.pt_state.chain_to_replica_idx
        pt_sampler = sampling.run(pt_sampler)
        pt_state = pt_sampler.pt_state
        self.assertEqual(pt_state.stats.round_idx, 3)
        self.assertEqual(pt_state.stats.scan_idx, 1)
        self.assertTrue(check_maps_inv_temps(pt_state))
        self.assertTrue(jnp.all(
            pt_state.chain_to_replica_idx == jnp.flip(init_chain_to_replica_idx)
        ))

        # check 2*n_replicas scans return to the initial permutation
        # 3 rounds == 2+4+8=14 scans ==> return to init array
        n_replicas=7
        n_rounds=3
        rng_key, run_key = random.split(rng_key)
        pt_sampler = build_test_pt_sampler(run_key, n_rounds, n_replicas)
        init_chain_to_replica_idx = pt_sampler.pt_state.chain_to_replica_idx
        pt_sampler = sampling.run(pt_sampler)
        pt_state = pt_sampler.pt_state
        self.assertEqual(pt_state.stats.round_idx, 4)
        self.assertEqual(pt_state.stats.scan_idx, 1)
        self.assertTrue(check_maps_inv_temps(pt_state))
        self.assertTrue(jnp.all(
            pt_state.chain_to_replica_idx == init_chain_to_replica_idx
        ))

        #######################################################################
        ## check resolvers with non-trivial swap decisions, using only low
        ## level functions and a random initial permutation
        #######################################################################

        n_replicas = 10
        id_perm = jnp.arange(n_replicas)
        swap_group_actions = initialization.init_swap_group_actions(n_replicas)
        rng_key, run_key = random.split(rng_key)
        chain_to_replica_idx = random.permutation(run_key, jnp.arange(n_replicas))
        replica_to_chain_idx = chain_to_replica_idx.argsort()

        for is_odd_scan in (0,1):
            rng_key, run_key = random.split(rng_key)
            proto_swap_decisions = random.bernoulli(
                run_key, shape=(n_replicas-1,)
            )
            new_chain_to_replica_idx = swaps.resolve_chain_to_replica_idx(
                is_odd_scan,
                proto_swap_decisions,
                chain_to_replica_idx,
                swap_group_actions
            )
            (
                replica_swap_partner,
                new_replica_to_chain_idx
            ) = swaps.resolve_replica_maps(
                replica_to_chain_idx, new_chain_to_replica_idx
            )
            # replica stays put if and only if it is a fixed point of
            # replica_swap_partner
            self.assertTrue(jnp.all(
                (new_replica_to_chain_idx == replica_to_chain_idx) ==
                (replica_swap_partner == id_perm)
            ))
            # replica_swap_partner is nilpotent
            self.assertTrue(
                jnp.all(
                    replica_swap_partner[replica_swap_partner] == id_perm
                )
            )
            # maps agree
            self.assertTrue(
                replica_chain_maps_agree(
                    new_replica_to_chain_idx, new_chain_to_replica_idx
                )
            )


    def test_caches_remain_valid_after_scan(self):
        """Test all caches except for `kinetic_energy`"""
        model, model_args, model_kwargs = toy_examples.toy_unid_example()
        kernel = autohmc.AutoMALA(model)
        pt_sampler = initialization.PT(
            kernel,
            rng_key = random.key(1),
            n_rounds = 2,
            n_replicas = 3,
            n_refresh = 1,
            model_args=model_args,
            model_kwargs=model_kwargs
        )
        pt_state = pt_sampler.pt_state

        for _ in range(sampling.total_scans(pt_sampler.n_rounds)):
            print(f"scan idx: {pt_state.stats.scan_idx}")
            pt_state = sampling.pt_scan(
                kernel,
                pt_state,
                pt_sampler.n_rounds,
                pt_sampler.n_refresh,
                model_args,
                model_kwargs,
                pt_sampler.swap_group_actions,
                pt_sampler.excluded_latent_vars,
                pt_sampler.thinning
            )
            replica_states = pt_state.replica_states

            # Note: `precond_state` is purposefully stale after a swap (it is
            # overwritten at the next exploration step, so there's no point in
            # moving it around. This is in contrast to BASE_precond_state!).
            # This means we cannot test kinetic energy cache for correctness
            # using this approach. See next test
            self.assertTrue(compare_mappings(
                replica_states,
                update_all_log_densities(kernel, replica_states),
                except_fields={"kinetic_energy"}
            ))


    def test_kinetic_energy_remains_valid(self):
        """Test `kinetic_energy` cache"""
        model, model_args, model_kwargs = toy_examples.toy_unid_example()
        kernel = autohmc.AutoMALA(model)
        pt_sampler = initialization.PT(
            kernel,
            rng_key = random.key(1),
            n_rounds = 2,
            n_replicas = 3,
            n_refresh = 1,
            model_args=model_args,
            model_kwargs=model_kwargs
        )
        pt_state = pt_sampler.pt_state

        ## for the current rng seed, the first failure happens at step 3
        for _ in range(3):
            pt_state = sampling.pt_scan(
                kernel,
                pt_state,
                pt_sampler.n_rounds,
                pt_sampler.n_refresh,
                model_args,
                model_kwargs,
                pt_sampler.swap_group_actions,
                pt_sampler.excluded_latent_vars,
                pt_sampler.thinning
            )

        replica_states = pt_state.replica_states

        # check broken
        print("This should pick up a difference in kinetic energy")
        self.assertFalse(compare_mappings(
            replica_states,
            update_all_log_densities(kernel, replica_states),
        ))

        # check it is due to to precond_state not being fresh
        self.assertFalse(jnp.allclose(
            replica_states.base_precond_state.var,
            replica_states.precond_state.var
        ))

        # fix by refreshing precond state
        fixed_replica_states = refresh_all_precond_state(
            kernel, replica_states
        )
        self.assertTrue(jnp.allclose(
            fixed_replica_states.base_precond_state.var,
            fixed_replica_states.precond_state.var
        ))

        # check that the pre-fix states had the correct cache all along
        # (exclude rng_key and precond state since they changed)
        self.assertTrue(compare_mappings(
            replica_states,
            update_all_log_densities(kernel, fixed_replica_states),
            except_fields={'rng_key', 'precond_state'}
        ))
        print("Difference was not due to `kinetic_energy` cache error!")



if __name__ == '__main__':
    unittest.main()
