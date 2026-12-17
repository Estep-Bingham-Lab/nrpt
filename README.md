# `nrpt`

[![Build Status](https://github.com/Estep-Bingham-Lab/nrpt/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/Estep-Bingham-Lab/nrpt/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/Estep-Bingham-Lab/nrpt/branch/main/graph/badge.svg)](https://codecov.io/gh/Estep-Bingham-Lab/nrpt)

*A JAX-based, NumPyro-compatible implementation of Non-Reversible Parallel Tempering (NRPT)*

**Warning:** `nrpt` is under active development.


## Installation

**Optional**: if you want to run your NumPyro models on an accelerator (GPU/TPU),
make sure to
[install the correct version of JAX](https://jax.readthedocs.io/en/latest/installation.html)
before proceeding. Otherwise, the following will install the default, CPU-only
version of JAX.

Using pip
```bash
pip install automcmc @ git+https://github.com/UBC-Stat-ML/automcmc.git
pip install nrpt @ git+https://github.com/Estep-Bingham-Lab/nrpt.git
```

## Example usage

**Note:** the plot requires the package
[`corner`](https://corner.readthedocs.io/en/latest/).

To showcase the power of `nrpt`, we will analyze a challenging benchmark problem
described in [Ballnus et al. 2017](https://doi.org/10.1186/s12918-017-0433-1).
The objective is to estimate the parameters of an Ordinary Differential Equation
(ODE) given noisy observations of its solution. The ODE itself was described in
[Leonhardt et al. 2014](https://doi.org/10.1016/j.nano.2013.11.008), while the
Bayesian formulation of the inference problem is from
[Ballnus et al. 2017](https://doi.org/10.1186/s12918-017-0433-1). The latter
shows an empirical comparison of several MCMC samplers on the ODE problem,
indicating that schemes that used Parallel Tempering were the only ones able
to accurately describe the posterior distribution. Indeed, its density is
bimodal and features narrow ridges.

Here we will show that `nrpt` can leverage an automatically tuned
sampler described in [Liu et al. (2025)](https://arxiv.org/abs/2410.18929)
to tackle this inference task. Our implementation leverages JAX automatic
vectorization to harness the power of modern accelerators like GPUs and TPUs
to allow for efficient simultaneous exploration of all densities in the
tempering path.
For brevity, we won't go into the details of the model here; be sure to check
the references if you are curious. We also assume that you are familiar with
NRPT. Beyond the [original paper](https://doi.org/10.1111/rssb.12464), a good
reference is the documentation of the Julia package
[Pigeons.jl](https://pigeons.run/stable/); `nrpt` is heavily inspired by it.

We will aim to reproduce Figure 6 in
[Ballnus et al. 2017](https://doi.org/10.1186/s12918-017-0433-1), which shows
a corner plot of the posterior samples of the unknown parameters of the ODE.
The model has been written in NumPyro and included in `nrpt`.
We can load it along all the required dependencies using (requires internet
connection to fetch the dataset)
```python
from jax import random
from jax import numpy as jnp

from numpyro.diagnostics import print_summary

from automcmc import autohmc
from automcmc import selectors

from nrpt import initialization
from nrpt import sampling
from nrpt import toy_examples

import numpy as np

import corner

model, model_args, model_kwargs = toy_examples.mrna()
```
`model` is a python function written using NumPyro primitives. This function
takes as input the observation times -- contained in the tuple `model_args` --
and the noisy observations inside the `model_kwargs` dictionary.

Following the NumPyro convention, we enclose the model in an MCMC sampler. In
`nrpt`, this sampler will be used as the *explorer* in the NRPT terminology.
Currently, `nrpt` only works with the MCMC samplers of the
[`automcmc` package](https://github.com/UBC-Stat-ML/automcmc). For this
example, we will use the AutoHMC sampler. This is a static HMC sampler (here we
use the default of 32 leapfrog steps) that continually modifies its step size
using the AutoStep criterion described in Liu et al. (2024). This adaptivity
not only allows us to tackle all the distributions in the tempering path with
the same sampler, it also enables a more faithful exploration of distributions
with complex geometries.

Now, wary readers may note that, since `nrpt` relies on vectorized sampling,
agressive adaptation may result in degraded performance as explorers targeting
different distributions may take wildly different times to execute a sampling
step (c.f. [Dance et al., 2025](https://icml.cc/virtual/2025/poster/45532)).
To minimize this effect, we reduce the variability of the duration of a
sampling step by using a deterministic version of the AutoStep criterion.
Specifically, the lower and upper bounds to the acceptance ratio are fixed
constants. Here we use $(0.5,0.85)$. Moreover, we only allow a single step
size mutation attempt -- which can be shrinking or growing depending on the
state of the sample -- further reducing the range of durations for the
sampling step. To implement the above choices, we run
```python
selector = selectors.DeterministicSymmetricSelector(
    p_lo=0.5, p_hi=0.85, max_n_iter=1
)
kernel = autohmc.AutoHMC(model, selector = selector)
```

With the explorer in place, we proceed to instantiate a `PTSampler` object
```python
pt_sampler = initialization.PT(
    kernel,
    rng_key = random.key(1),
    n_rounds = 14,
    n_replicas = 15,
    n_refresh = 1,
    model_args=model_args,
    model_kwargs=model_kwargs
)
```
Note that the model arguments are passed to the constructor. There are
several other settings being provided:

- A JAX PRNG key, used to draw (pseudo-)random variates.
- The number of NRPT rounds is set to 14, so that a total of
$2^{14}$=16384 samples -- corresponding to the last round -- are returned.
- The number of replicas is set to 15, which is roughly 2.5 times the global
barrier $\Lambda$ of the problem. This is the ideal minimum number of chains
needed for NRPT to correctly bootstrap itself via adaptation. The number of
replicas can be increased past this point until either device memory is
exhausted or until significant speed deterioration is observed. Of course,
since $\Lambda$ is a priori unknown, setting `n_replicas` requires some iteration.
- The number of explorer refreshments within each exploration step is set to the
minimal value of 1. This is enough to achieve a worse-case autocorrelation of
the log-likelihood (across replicas) of less than 0.98 in the last round, which
is a good rule-of-thumb threshold to assert that the explorers are able to
refresh the states across the whole path of distributions.

We run NRPT typing (takes less than 4 minutes on an Nvidia RTX 2000 Ada
generation laptop GPU)
```python
pt_sampler = sampling.run(pt_sampler)
```
The above will produce an output similar to this
```
  R |        Δt |       ETA |    Λ |      logZ | ρ (mean/max/amax) | newβ₁ | α (min/mean) | AC (mean/max)
----------------------------------------------------------------------------------------------------------
  1     0:00:05    23:31:34    4.5   -8.23e+07    0.32 / 1.00 /  7   6e-06    0.00 / 0.09     nan / nan
  2     0:00:00     0:03:60    6.7   -1.98e+06    0.48 / 0.75 /  9   5e-06    0.00 / 0.24     0.99 / 1.00
  3     0:00:00     0:03:44    5.0   -8.93e+04    0.35 / 0.75 / 13   4e-09    0.00 / 0.32     0.98 / 1.74
  4     0:00:00     0:03:48    5.0   -8.19e+02    0.36 / 1.00 / 13   2e-12    0.00 / 0.34     nan / nan
  5     0:00:00     0:03:44    3.8   -7.85e+02    0.27 / 0.55 /  8   8e-07    0.03 / 0.29     0.75 / 1.00
  6     0:00:00     0:03:42    6.0   -7.51e+02    0.43 / 0.83 / 11   3e-08    0.00 / 0.17     0.94 / 1.08
  7     0:00:01     0:03:41    7.2   -7.16e+02    0.51 / 1.00 / 10   5e-07    0.00 / 0.14     0.83 / 1.00
  8     0:00:02     0:03:39    7.6   -6.39e+02    0.54 / 0.93 /  6   4e-06    0.00 / 0.14     0.86 / 1.00
  9     0:00:03     0:03:36    8.0   -5.52e+02    0.57 / 0.97 / 13   3e-06    0.00 / 0.17     0.87 / 1.01
 10     0:00:07     0:03:29    7.1   -4.89e+02    0.51 / 1.00 / 10   1e-06    0.00 / 0.30     0.91 / 1.00
 11     0:00:14     0:03:14    5.9   -3.88e+02    0.42 / 0.81 /  3   1e-07    0.22 / 0.61     0.83 / 0.99
 12     0:00:28     0:02:47    6.1   -3.70e+02    0.44 / 0.60 /  5   6e-07    0.06 / 0.61     0.83 / 0.99
 13     0:00:56     0:01:51    6.1   -3.71e+02    0.44 / 0.50 /  5   3e-07    0.41 / 0.51     0.83 / 0.96
 14     0:01:52     0:00:00    6.2   -3.71e+02    0.44 / 0.48 /  9   4e-07    0.35 / 0.60     0.83 / 0.97
```
From left to right, the figures shown here correspond to:

- The round index
- The duration of the round
- The estimated time until sampling is completed. Note that this is very
inaccurate in the earlier rounds. It begins to stabilize roughly after round 7,
depending on the complexity of the target.
- Estimate of the global barrier, which at the last round is
$\Lambda \approx 6.2$.
- Estimate of the log-normalization constant, which in the last round gives
$\log(\mathcal{Z})\approx -371$.
- Average and worst-case swap rejection probabilities. When the average is
close to the maximum -- as in the last 3 rounds -- the ideal *equi-rejection*
condition has been approximately attained.
- The `amax` field in the previous column indicates the chain index that
shows the highest rejection probability. That is, when
`amax=i`, it means that the swap between chains `i` and `i+1` shows the highest
rejection rate.
- The updated value of the first non-zero inverse temperature. This helps with
diagnosing high rejection rates for `amax=0`.
- Average and worst-case explorer acceptance probabilities. If the explorer is
working correctly along the path of distributions, we expect both values
to be away from 0 and 1.
- Average and worst-case autocorrelation (AC) of the log-likelihood before and
after the exploration steps. As described above, the number of refreshments
was set so that the maximum was below 0.95. **Note**: the estimator does not
behave well in small samples, which is why we can see autocorrelation values
larger than one in earlier rounds.

We can now extract the samples and use the `print_summary` function from
NumPyro to show a brief description of the latent values of the model
```python
samples = pt_sampler.pt_state.samples
print_summary(samples, group_by_chain=False)
```
```
                 mean       std    median      5.0%     95.0%     n_eff     r_hat
      lbeta     -1.87      0.95     -2.14     -2.82     -0.66    134.91      1.00
     ldelta     -1.40      0.94     -0.79     -2.60     -0.66    222.72      1.00
       lkm0      1.08      0.02      1.08      1.05      1.12    256.35      1.00
    log_lik   -349.58      1.79   -349.24   -352.15   -347.04    243.09      1.00
  log_prior     -7.63      0.38     -7.51     -7.91     -7.37    430.43      1.00
     lsigma      0.40      0.02      0.40      0.36      0.44    203.75      1.00
        lt0      0.18      0.03      0.18      0.13      0.23    259.35      1.00
```
The summary includes the model parameters as well as the log prior, log likelihood,
and log joint---corresponding to log posterior plus the log density
of the momentum. For all these quantities, we see effective sample sizes (`n_eff`)
of over 100, together with $\hat R$ diagnostics close to 1. This indicates
successfull exploration of the posterior distribution.

Finally, we can recreate the corner plot in Ballnus et al. (2017) using
```python
transformed_samples = np.array(jnp.vstack(
    [
        samples['lt0'],
        samples['lkm0'],
        samples['lbeta'],
        samples['ldelta'],
        samples['lsigma']
    ]
).swapaxes(0,1))
figure = corner.corner(
    transformed_samples,
    labels=[
        r"$\log_{10}(t_0)$",
        r"$\log_{10}(\kappa)$",
        r"$\log_{10}(\beta)$",
        r"$\log_{10}(\delta)$",
        r"$\log_{10}(\sigma)$",
    ],
    quantiles=[0.16, 0.5, 0.84],
    show_titles=True,
    title_kwargs={"fontsize": 12},
    plot_contours=False,
    smooth=False,
    plot_density=False,
    data_kwargs={'color': (0.0,0.6056031611752245,0.9786801175696073)}
)
figure.savefig('mrna_corner.png', bbox_inches='tight')
```
![Corner plot](./docs/_static/img/mrna_corner.png)

Note that the posterior is clearly bimodal. Not only that, the shapes
of these two modes are completely different. Moreover, there is a clear
ridge visible in the $(\log_{10}(\beta),\log_{10}(\delta))$ plot. These
features make this problem extremely hard to tackle using traditional
MCMC algorithms.




## References

Syed, S., Bouchard-Côté, A., Deligiannidis, G., & Doucet, A. (2022).
[Non-reversible parallel tempering: a scalable highly parallel MCMC scheme](https://doi.org/10.1111/rssb.12464).
*Journal of the Royal Statistical Society Series B: Statistical Methodology*, 84(2), 321-350.

Liu, T., Surjanovic, N., Biron-Lattes, M., Bouchard-Côté, A., & Campbell, T. (2024).
[AutoStep: Locally adaptive involutive MCMC](https://arxiv.org/abs/2410.18929).
*arXiv preprint arXiv:2410.18929*. Accepted to ICML 2025.


## TODO

- Documentation
