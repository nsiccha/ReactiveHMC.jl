# ReactiveHMC.jl

> **Discontinued.** ReactiveHMC is retained as a reference implementation.
> New kernel development continues in [ReactiveKernels.jl](https://github.com/nsiccha/ReactiveKernels.jl),
> and sampler development continues in ReactiveKernelMethods.jl, built on ReactiveKernels.
> ReactiveKernelMethods is currently private and requires access to use.
> The APIs and examples below describe the historical implementation.

[![Dev Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://nsiccha.github.io/ReactiveHMC.jl/dev/)
[![CI](https://github.com/nsiccha/ReactiveHMC.jl/actions/workflows/test.yml/badge.svg)](https://github.com/nsiccha/ReactiveHMC.jl/actions/workflows/test.yml)

Hamiltonian Monte Carlo implementation built on [ReactiveObjects.jl](https://github.com/nsiccha/ReactiveObjects.jl).

## Features

- **Multiple phase point types**: Euclidean, Riemannian, SoftAbs, and relativistic geometries
- **Integrators**: leapfrog, generalized leapfrog, and implicit midpoint
- **NUTS sampler**: No-U-Turn Sampler with dynamic trajectory length
- **Adaptation**: step size and mass matrix tuning

## Historical installation

```julia
using Pkg
Pkg.add(url="https://github.com/nsiccha/ReactiveHMC.jl")
```

## Related packages

- [ReactiveObjects.jl](https://github.com/nsiccha/ReactiveObjects.jl) -- reactive kernel framework powering the phase point computations
- [WarmupHMC.jl](https://github.com/nsiccha/WarmupHMC.jl) -- high-level sampling and warm-up
- [Treebars.jl](https://github.com/nsiccha/Treebars.jl) -- tree-structured progress bars for sampling runs
