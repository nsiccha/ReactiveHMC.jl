module HMCRefreshTests

using Test, Random, LinearAlgebra, ReactiveHMC

@testset "HMC refresh uses the accepted position's metric" begin
    pot(x) = sum(abs2, x) / 2
    grad(x) = (pot(x), copy(x))
    metric(x) = (pot(x), copy(x), Diagonal(1 .+ abs2.(x)))
    # These orchestration checks never request a metric derivative.
    metric_grad(x) = error("unexpected metric derivative evaluation")

    # Cover both an ordinary rejection and an early divergence return.
    for min_dham in (-Inf, -1000.0)
        rng = Xoshiro(123)
        pp = riemannian_phasepoint(pot, grad, metric, metric_grad, [1.0], [0.0])
        seen_momenta = Vector{Float64}[]
        propose! = p -> begin
            push!(seen_momenta, copy(p.mom))
            p.pos = [1000.0]
        end
        state = hmc_state(pp; rng, step_f=propose!, min_dham)

        step!(state)
        @test state.init.pos == [1.0]
        @test state.fwd.pos == [1000.0]
        @test state.init.metric != state.fwd.metric
        @test state.diverged == isfinite(min_dham)

        reference_rng = copy(rng)
        expected_momentum = sqrt(state.init.metric) * randn!(reference_rng, zeros(1))
        step!(state)
        @test seen_momenta[2] == expected_momentum
        @test state.init.pos == [1.0]
    end

    @testset "constant metric retains the Gaussian transform" begin
        rng = Xoshiro(456)
        reference_rng = copy(rng)
        mass = Diagonal([2.0, 0.5])
        pp = euclidean_phasepoint(pot, grad, mass, [1.0, 2.0], zeros(2))
        state = hmc_state(pp; rng, step_f=identity)
        expected_momentum = sqrt(mass) * randn!(reference_rng, zeros(2))
        step!(state)
        @test state.init.mom == expected_momentum
        @test state.init.pos == [1.0, 2.0]
        # A zero Hamiltonian error still consumes the Metropolis draw.
        randexp(reference_rng)
        @test rand(rng) == rand(reference_rng)
    end
end

end # module HMCRefreshTests
