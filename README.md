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
constants. Here we use $(0.5,0.95)$. Moreover, we only allow a single step
size mutation attempt -- which can be shrinking or growing depending on the
state of the sample -- further reducing the range of durations for the
sampling step. To implement the above choices, we run
```python
selector = selectors.DeterministicSymmetricSelector(
    p_lo=0.5, p_hi=0.95, max_n_iter=1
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
    n_refresh = 2,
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
- The number of explorer refreshments within each exploration step is set to 2.
This is enough to achieve a worse-case autocorrelation of the log-likelihood
(across replicas) of less than 0.95 in the last rounds, which
is a good rule-of-thumb threshold to assert that the explorers are able to
refresh the states across the whole path of distributions.

We run NRPT typing
```python
pt_sampler = sampling.run(pt_sampler)
```
The above will produce an output similar to this
```
  R |        Δt |       ETA |    Λ |      logZ | ρ (mean/max/amax) | newβ₁ | α (min/mean) | AC (mean/max)
----------------------------------------------------------------------------------------------------------
  1     0:00:05    24:39:17    5.4   -8.23e+07    0.39 / 1.00 /  7   1e-08    0.00 / 0.17     nan / nan
  2     0:00:00     0:04:16    6.0   -1.51e+06    0.43 / 0.74 /  2   6e-10    0.00 / 0.30     0.90 / 1.00
  3     0:00:00     0:04:48    4.1   -3.84e+04    0.29 / 0.62 / 13   9e-07    0.00 / 0.37     0.87 / 1.03
  4     0:00:00     0:04:32    2.8   -8.15e+02    0.20 / 0.44 / 10   4e-13    0.18 / 0.44     0.57 / 1.23
  5     0:00:00     0:03:08    5.4   -7.82e+02    0.39 / 0.77 / 13   3e-07    0.00 / 0.30     0.68 / 1.00
  6     0:00:00     0:03:07    6.2   -7.72e+02    0.45 / 0.71 / 11   2e-07    0.00 / 0.19     0.81 / 1.01
  7     0:00:01     0:03:07    8.5   -6.94e+02    0.61 / 0.98 /  9   3e-06    0.00 / 0.17     0.75 / 1.00
  8     0:00:01     0:03:06    7.7   -5.99e+02    0.55 / 0.98 /  9   2e-06    0.00 / 0.13     0.90 / 1.00
  9     0:00:03     0:03:02    7.2   -4.36e+02    0.51 / 1.00 /  9   1e-06    0.00 / 0.31     0.79 / 0.99
 10     0:00:06     0:02:56    5.8   -3.72e+02    0.42 / 0.79 /  3   4e-08    0.20 / 0.67     0.69 / 0.98
 11     0:00:12     0:02:45    6.1   -3.70e+02    0.44 / 0.65 /  5   7e-07    0.00 / 0.50     0.75 / 1.00
 12     0:00:24     0:02:21    6.1   -3.70e+02    0.44 / 0.51 /  6   3e-07    0.47 / 0.61     0.73 / 0.93
 13     0:00:47     0:01:34    6.1   -3.71e+02    0.44 / 0.47 /  6   4e-07    0.37 / 0.59     0.73 / 0.93
 14     0:01:34     0:00:00    6.1   -3.70e+02    0.44 / 0.46 / 13   4e-07    0.33 / 0.59     0.73 / 0.94
```
The process takes about 3 minutes on an Nvidia RTX 2000 Ada generation
laptop GPU. From left to right, the figures shown here correspond to:

- The round index
- The duration of the round
- The estimated time until sampling is completed. Note that this is very
inaccurate in the earlier rounds. It begins to stabilize roughly after round 7,
depending on the complexity of the target.
- Estimate of the global barrier, which at the last round is
$\Lambda \approx 6.1$.
- Estimate of the log-normalization constant, which in the last round gives
$\log(\mathcal{Z})\approx -370$.
- Average and worst-case swap rejection probabilities. When the average is
close to the maximum -- as in the last 3 rounds -- the ideal *equi-rejection*
condition has been approximately attained. The `amax` field indicates the
chain index that shows the highest rejection probability. That is, when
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
      lbeta     -1.59      1.06     -0.80     -2.98     -0.66    121.75      1.00
     ldelta     -1.78      1.03     -2.09     -2.91     -0.66    163.44      1.00
       lkm0      1.08      0.02      1.08      1.05      1.12    370.99      1.01
    log_lik   -349.64      1.78   -349.29   -352.11   -346.97    385.55      1.00
  log_prior     -7.70      0.64     -7.53     -8.12     -7.37    498.42      1.01
     lsigma      0.40      0.03      0.40      0.35      0.44    202.49      1.00
        lt0      0.18      0.03      0.18      0.13      0.23    374.32      1.01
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


For completeness, we note that `automcmc` offers an alternative
vectorization-friendly step size selector, corresponding to the dual-averaging
approach used in popular PPLs like Stan. Its main benefit is that it requires
no additional density evaluations versus a non-adaptive implementation, making
it attractive when target evaluation is expensive. On the
other hand, it's main drawback relative to the AutoStep selectors is that dual
averaging adaptation does not result in a proper MCMC sampler. Therefore,
adaptation must be turned-off in the last round to obtain consistent samples.
But since the step size is fixed in the last round, the sampler is less
effective at exploring densities with multi-scale geometries (see the AutoStep
paper for a discussion). For example, here we have to double `n_refresh` in
order to obtain a comparable sample quality
```python
kernel = autohmc.AutoHMC(model, selector = selectors.DualAveragingSelector())
pt_sampler = initialization.PT(
    kernel,
    rng_key = random.key(1),
    n_rounds = 14,
    n_replicas = 15,
    n_refresh = 4,
    model_args=model_args,
    model_kwargs=model_kwargs
)
pt_sampler = sampling.run(pt_sampler)
```
```
  R |        Δt |       ETA |    Λ |      logZ | ρ (mean/max/amax) | newβ₁ | α (min/mean) | AC (mean/max)
----------------------------------------------------------------------------------------------------------
  1     0:00:04    18:29:60    2.5   -6.68e+07    0.18 / 0.57 / 10   3e-07    0.12 / 0.52    -53125.49 / 4.31
  2     0:00:00     0:02:24    4.4   -2.57e+05    0.32 / 1.00 / 13   2e-06    0.52 / 0.63     0.68 / 2.74
  3     0:00:00     0:02:16    4.5   -6.91e+04    0.32 / 0.87 / 13   3e-12    0.53 / 0.63     0.27 / 1.00
  4     0:00:00     0:02:12    5.8   -7.35e+02    0.42 / 0.94 /  7   4e-06    0.60 / 0.64     0.50 / 1.36
  5     0:00:00     0:02:12    6.9   -5.41e+02    0.49 / 0.97 /  4   1e-08    0.63 / 0.65     0.66 / 1.01
  6     0:00:00     0:01:40    6.4   -3.87e+02    0.46 / 0.96 /  5   1e-06    0.63 / 0.65     0.66 / 0.92
  7     0:00:00     0:01:30    5.6   -3.67e+02    0.40 / 0.92 /  4   2e-08    0.63 / 0.65     0.60 / 0.84
  8     0:00:01     0:01:29    5.9   -3.71e+02    0.42 / 0.78 /  6   9e-07    0.64 / 0.65     0.65 / 0.97
  9     0:00:01     0:01:28    6.0   -3.71e+02    0.43 / 0.64 /  5   5e-07    0.64 / 0.65     0.68 / 0.90
 10     0:00:03     0:01:25    6.2   -3.71e+02    0.44 / 0.55 /  4   6e-07    0.64 / 0.65     0.67 / 0.93
 11     0:00:06     0:01:19    6.2   -3.70e+02    0.44 / 0.50 / 12   4e-07    0.65 / 0.65     0.68 / 0.93
 12     0:00:11     0:01:08    6.3   -3.71e+02    0.45 / 0.50 /  6   5e-07    0.65 / 0.65     0.68 / 0.93
 13     0:00:23     0:00:45    6.1   -3.71e+02    0.44 / 0.51 /  4   4e-07    0.65 / 0.65     0.68 / 0.93
 14     0:00:40     0:00:00    6.1   -3.70e+02    0.44 / 0.47 /  6   4e-07    0.46 / 0.66     0.68 / 0.91
```
In spite of the increase in `n_refresh`, the runtime is roughly halved thanks
to dual-averaging requiring no additional target evaluations. Estimates of
$\Lambda$ and $\log(\mathcal{Z})$ are identical to the previous case.
```python
print_summary(pt_sampler.pt_state.samples, group_by_chain=False)
```
```
                 mean       std    median      5.0%     95.0%     n_eff     r_hat
      lbeta     -1.53      0.99     -0.80     -2.78     -0.66    293.37      1.01
     ldelta     -1.81      1.03     -2.10     -2.99     -0.66    248.94      1.00
       lkm0      1.08      0.02      1.09      1.05      1.12    231.74      1.00
    log_lik   -349.64      1.74   -349.34   -352.12   -347.08    517.29      1.01
  log_prior     -7.66      0.40     -7.53     -7.97     -7.37    358.90      1.00
     lsigma      0.40      0.03      0.39      0.35      0.44    404.56      1.00
        lt0      0.18      0.03      0.18      0.13      0.23    289.51      1.00
```
Worst-case ESS improves with respect to the AutoStep selector, with no
substantive difference in the estimated posterior moments and quantiles.


## References

Syed, S., Bouchard-Côté, A., Deligiannidis, G., & Doucet, A. (2022).
[Non-reversible parallel tempering: a scalable highly parallel MCMC scheme](https://doi.org/10.1111/rssb.12464).
*Journal of the Royal Statistical Society Series B: Statistical Methodology*, 84(2), 321-350.

Liu, T., Surjanovic, N., Biron-Lattes, M., Bouchard-Côté, A., & Campbell, T. (2024).
[AutoStep: Locally adaptive involutive MCMC](https://arxiv.org/abs/2410.18929).
*arXiv preprint arXiv:2410.18929*. Accepted to ICML 2025.


## TODO

- Documentation
