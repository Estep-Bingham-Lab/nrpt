import jax
from jax import lax

from numpyro.handlers import seed, trace
from numpyro.infer import util

from nrpt import utils

# sample from prior using NumPyro handlers
def sample_from_prior(model, model_args, model_kwargs, rng_key):
    traced_model = trace(seed(model, rng_seed=rng_key))
    exec_trace = traced_model.get_trace(*model_args, **model_kwargs)
    params = {
        name: site["value"] for name, site in exec_trace.items()
        if site["type"] == "sample" and not site["is_observed"]
    }
    return util.unconstrain_fn(model, model_args, model_kwargs, params)


# make a new kernel state by refreshing the sample field from the prior
def sample_iid_kernel_state(
        kernel,
        model_args,
        model_kwargs,
        kernel_state
    ):
    # make PRNG keys
    new_rng_key, x_key = jax.random.split(kernel_state.rng_key)

    # sample x from the prior in unconstrained space, then store along with
    # the updated master PRNG key
    unconstrained_sample = sample_from_prior(
        kernel.model, model_args, model_kwargs, x_key
    )
    kernel_state = kernel_state.replace(
        rng_key=new_rng_key,
        **{kernel.sample_field: unconstrained_sample}
    )

    # to match the behavior of the mcmc step, refresh aux vars and recompute
    # log density buffers, then return
    return kernel.update_log_densities(kernel.refresh_aux_vars(kernel_state))


# sequentially sample multiple times, discard intermediate states
def loop_sample(
        kernel,
        n_refresh,
        model_args,
        model_kwargs,
        replica_states,
        do_adapt_after_step
    ):
    """
    Performs `n_refresh` Markov steps with the provided kernel on all the
    replicas in vectorized mode. Returns only the last state of each chain.

    :param kernel: A sampler.
    :param n_refresh: Number of Markov steps to take with the sampler.
    :param model_args: Model arguments.
    :param model_kwargs: Model keyword arguments.
    :param replica_states: Current replica states.
    :param do_adapt_after_step: Should the explorer be allowed to adapt
        its parameters after each step?
    :return: Updated replica states.
    """
    return lax.scan(
        lambda state, _: (
            kernel.sample(state,model_args,model_kwargs,do_adapt_after_step),
            None
        ),
        replica_states,
        length=n_refresh
    )[0]


# Exploration step
#
# Note on implementation:
# An alternative to the current approach would be to have a `cond`-based
# dispatcher at the chain level that sends the ref to iid sampling and all
# others to loop sampling. The problem is that when that dispatcher is vmapped,
# the `cond` is replaced with a `jnp.where` so both branches are executed for
# all replicas. Whereas with the current approach, we only dispatch the loop
# to all replicas, but the iid sampling is guaranteed to be carried out only
# once, which cuts down on (expensive) target evaluations
def exploration_step(
        kernel,
        pt_state,
        n_refresh,
        model_args,
        model_kwargs,
        do_adapt_after_step
    ):
    """
    Exploration step.
    """
    # use the kernel vectorized sampling mode
    replica_states = loop_sample(
        kernel,
        n_refresh,
        model_args,
        model_kwargs,
        pt_state.replica_states,
        do_adapt_after_step
    )

    # if there is a model available, draw an iid sample from reference and
    # update the state of the replica handling it
    if kernel.model is not None:
        # grab the state of the replica handling the reference
        # need to be discern between mapped and non-mapped fields
        ref_replica_idx = pt_state.chain_to_replica_idx[0]
        ref_replica_state = utils.extract_replica_state(
            replica_states, ref_replica_idx
        )

        # draw the iid sample
        ref_replica_state = sample_iid_kernel_state(
            kernel,
            model_args,
            model_kwargs,
            ref_replica_state
        )

        # update the corresponding replica state
        replica_states = utils.update_replica_state(
            replica_states, ref_replica_state, ref_replica_idx
        )

    # update the pt state and return
    return pt_state._replace(replica_states=replica_states)
