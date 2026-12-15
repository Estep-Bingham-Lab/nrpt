from operator import itemgetter

import jax
from jax import numpy as jnp
from jax.typing import ArrayLike

from automcmc import automcmc

def is_increasing(x):
    assert jnp.ndim(x) == 1
    return jnp.all(x[1:] >= x[:-1])


def extract_replica_state(
        replica_states: automcmc.AutoMCMCState,
        replica_idx: ArrayLike,
    ) -> automcmc.AutoMCMCState:
    """
    Extract a specific replica's state from the full collection.

    :param replica_states: all states.
    :param replica_idx: replica index.
    :return: state of the requested index.
    """
    in_axes = automcmc.in_axes_builder(replica_states)
    replica_dict = {
        k: (
            jax.tree.map(itemgetter(replica_idx), v)
            if in_axes[k] is not None
            else v
        )
        for k, v in replica_states.items()
    }
    return type(replica_states)(replica_dict)


def update_replica_state(
        replica_states: automcmc.AutoMCMCState,
        replica_state: automcmc.AutoMCMCState,
        replica_idx: ArrayLike,
    ) -> automcmc.AutoMCMCState:
    """
    Update a specific replica's state in the full collection.

    :param replica_states: all states.
    :param replica_states: the updated replica state.
    :param replica_idx: replica index.
    :return: updated collection of states.
    """
    in_axes = automcmc.in_axes_builder(replica_states)
    setter_fn = lambda col, x: col.at[replica_idx].set(x)
    replica_dict = {
        k: (
            jax.tree.map(setter_fn, v, replica_state[k])
            if in_axes[k] is not None
            else v
        )
        for k, v in replica_states.items()
    }
    return type(replica_states)(replica_dict)

