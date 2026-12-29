using LowLevelParticleFiltersMTK
using LowLevelParticleFilters
using LowLevelParticleFilters: SimpleMvNormal
using ModelingToolkit
using SeeToDee
using Test
using Plots
using StaticArrays
using LinearAlgebra
using ForwardDiff

# @testset "LowLevelParticleFiltersMTK.jl" begin
t = ModelingToolkit.t_nounits
D = ModelingToolkit.D_nounits

@component function SimpleSys(; name)
    pars = @parameters begin
    end

    vars = @variables begin
        x(t) = 0
        u(t) = 0
        y(t)
        w(t), [disturbance = true, input = true]
    end

    equations = [
        D(x) ~ -x + u + w # Explicitly encode where dynamics noise enters the system with w
        y ~ x
    ]

    return ODESystem(equations, t; name)
end

@named model = SimpleSys()
cmodel = complete(model)
inputs = [cmodel.u]
outputs = [cmodel.y]
disturbance_inputs = [cmodel.w]


nw = length(disturbance_inputs)
ny = length(outputs)
R1 = SMatrix{nw,nw}(0.1I(nw))
R2 = SMatrix{ny,ny}(0.1I(ny))

df = SimpleMvNormal(R1)
dg = SimpleMvNormal(R2)

Ts = 0.1
discretization = (f,Ts,x_inds,a_inds,nu)->SeeToDee.Rk4(f, Ts)

prob = StateEstimationProblem(cmodel, inputs, outputs; disturbance_inputs, df, dg, discretization, Ts)
ekf = get_filter(prob, ExtendedKalmanFilter)
ukf = get_filter(prob, UnscentedKalmanFilter)

u = [randn(1) for _ in 1:10]
x,u,y = simulate(ekf, u, dynamics_noise=true, measurement_noise=true)


fsole = forward_trajectory(ekf, u, y)
fsolu = forward_trajectory(ukf, u, y)
sole = StateEstimationSolution(fsole, prob)
solu = StateEstimationSolution(fsolu, prob)

@test fsole.xt ≈ fsolu.xt
@test fsole.Rt ≈ fsolu.Rt

using Plots
plot(fsole, size=(1000, 1000))
plot!(fsole.t, reduce(hcat, x)')

plot(fsolu, size=(1000, 1000))
plot!(fsolu.t, reduce(hcat, x)')


plot(sole)
plot!(solu)


plot(sole, idxs=cmodel.y^2 + 0.1*sin(cmodel.u))
plot!(solu, idxs=cmodel.y^2 + 0.1*sin(cmodel.u))

##
@test sole[cmodel.x] == sole[cmodel.y]

@testset "static keyword argument" begin
    # Test default behavior (static=true)
    prob_static = StateEstimationProblem(cmodel, inputs, outputs; disturbance_inputs, df, dg, discretization, Ts, static=true)
    @test prob_static.d0.μ isa SVector
    @test prob_static.d0.Σ isa SMatrix

    # Test with static=false
    prob_dynamic = StateEstimationProblem(cmodel, inputs, outputs; disturbance_inputs, df, dg, discretization, Ts, static=false)
    @test prob_dynamic.d0.μ isa Vector
    @test prob_dynamic.d0.Σ isa Matrix

    # Test backward compatibility (default should be static=true)
    prob_default = StateEstimationProblem(cmodel, inputs, outputs; disturbance_inputs, df, dg, discretization, Ts)
    @test prob_default.d0.μ isa SVector
    @test prob_default.d0.Σ isa SMatrix

    # Verify filters work with both array types
    ekf_static = get_filter(prob_static, ExtendedKalmanFilter)
    ekf_dynamic = get_filter(prob_dynamic, ExtendedKalmanFilter)

    # Test that both filters can process the same data
    fsole_static = forward_trajectory(ekf_static, u, y)
    fsole_dynamic = forward_trajectory(ekf_dynamic, u, y)

    # Results should be approximately equal regardless of array type
    @test fsole_static.xt[end] ≈ fsole_dynamic.xt[end]
    @test fsole_static.Rt[end] ≈ fsole_dynamic.Rt[end]

    # The output function returns the same array type, and the EKF does not allocate with static arrays
    @test prob_static.g(prob_static.d0.μ, SA[0.0], prob_static.p, 0.0) isa SVector
    @test prob_dynamic.g(prob_dynamic.d0.μ, [0.0], prob_dynamic.p, 0.0) isa Vector
    step!(kf, u, y, p) = (correct!(kf, u, y, p, 0.0); predict!(kf, u, p, 0.0); nothing)
    allocations(kf, u, y, p) = (step!(kf, u, y, p); @allocated step!(kf, u, y, p))
    @test allocations(ekf_static, SA[0.0], SA[0.0], ekf_static.p) == 0
end

@testset "DAE UKF" begin
    @info "testing DAE UKF"
    include("test_daeukf.jl")
end


@testset "propagate_distribution uses kf.state_mean / kf.state_cov (UKF)" begin
    # Build a UKF where state_mean / state_cov are sentinel wrappers around the
    # defaults that record they were called. propagate_distribution must invoke
    # the kf's own functions, not hard-coded weighted_mean/weighted_cov.
    state_mean_called = Ref(0)
    state_cov_called  = Ref(0)
    function tagged_mean(xs, W)
        state_mean_called[] += 1
        LowLevelParticleFilters.weighted_mean(xs, W)
    end
    function tagged_cov(xs, m, W)
        state_cov_called[] += 1
        LowLevelParticleFilters.weighted_cov(xs, m, W)
    end

    prob_p = StateEstimationProblem(cmodel, inputs, outputs; disturbance_inputs, df, dg, discretization, Ts)
    ukf_tagged = UnscentedKalmanFilter{false,false,true,false}(
        prob_p.f, prob_p.g, prob_p.df.Σ, prob_p.dg.Σ, prob_p.d0;
        prob_p.Ts, prob_p.nu, prob_p.ny, prob_p.nx, prob_p.p,
        state_mean = tagged_mean, state_cov = tagged_cov,
    )

    f = x -> 2.0 .* x
    d_in = SimpleMvNormal(SVector(0.5), SMatrix{1,1}(0.25))
    propagate_distribution(f, ukf_tagged, d_in)

    @test state_mean_called[] >= 1
    @test state_cov_called[]  >= 1
end


@testset "x0map mixed Distribution/scalar errors" begin
    using Distributions
    # All Distribution -> OK (no error)
    prob_dist = StateEstimationProblem(cmodel, inputs, outputs;
        disturbance_inputs, df, dg, discretization, Ts,
        x0map = [cmodel.x => Normal(0.0, 1.0)])
    @test prob_dist isa StateEstimationProblem

    # All scalar -> OK (no error)
    prob_sc = StateEstimationProblem(cmodel, inputs, outputs;
        disturbance_inputs, df, dg, discretization, Ts,
        x0map = [cmodel.x => 0.0])
    @test prob_sc isa StateEstimationProblem

    # Mixed -> must error
    bad = [cmodel.x => Normal(0.0, 1.0), cmodel.u => 0.5]
    @test_throws ErrorException StateEstimationProblem(cmodel, inputs, outputs;
        disturbance_inputs, df, dg, discretization, Ts, x0map = bad)
end

@testset "init=true exercises the InitializationProblem code path" begin
    # Smoke test for the init=true branch: with a parametric model, verify the
    # constructor runs, parameters are read from initsol, and the resulting
    # filter can process a trajectory.
    @component function ParamSys(; name)
        @parameters a = 2.0
        @variables begin
            x(t) = 0.0
            u(t) = 0.0
            y(t)
            w(t), [disturbance = true, input = true]
        end
        eqs = [D(x) ~ -a*x + u + w, y ~ x]
        ODESystem(eqs, t; name)
    end
    @named ps_model = ParamSys()
    cps = complete(ps_model)

    prob_init = StateEstimationProblem(cps, [cps.u], [cps.y];
        disturbance_inputs=[cps.w], df, dg, discretization, Ts,
        pmap = Dict(cps.a => 3.5),
        init = true)
    # Single parameter `a` set via pmap, read back from initsol.ps[a]
    @test prob_init.p == (3.5,)

    # End-to-end: filter should run on the trajectory
    ekf_init = get_filter(prob_init, ExtendedKalmanFilter)
    fsol_init = forward_trajectory(ekf_init, u, y)
    @test length(fsol_init.xt) == length(u)
end

@testset "EstimatedOutput(kf,...) defaults t from passed kf" begin
    # Build a fresh prob/EKF and advance the filter so its index > 0
    prob_t = StateEstimationProblem(cmodel, inputs, outputs;
        disturbance_inputs, df, dg, discretization, Ts)
    ekf_t = get_filter(prob_t, ExtendedKalmanFilter)
    u0 = [0.0]
    y0 = [0.0]
    for _ = 1:3
        LowLevelParticleFilters.predict!(ekf_t, u0)
        LowLevelParticleFilters.correct!(ekf_t, u0, y0)
    end
    @assert ekf_t.t > 0

    # Output expression that depends on time: 2*t (using the global iv)
    eo = EstimatedOutput(ekf_t, prob_t, 2 * t)
    # default t should be LowLevelParticleFilters.index(kf)*kf.Ts
    expected_t = 2 * (LowLevelParticleFilters.index(ekf_t) * ekf_t.Ts)
    out = eo(ekf_t, u0)
    @test out.μ[1] ≈ expected_t

    # explicit t override
    out_override = eo(ekf_t, u0, ekf_t.p, 5.0)
    @test out_override.μ[1] ≈ 10.0
end


@testset "initial values and array elements as inputs" begin
    @variables x(t)=2.0 z(t) y(t) w(t) (v(t))[1:2]=zeros(2)
    function initial_problem(dynamics, output; split)
        @named model = System([D(x) ~ dynamics + v[1] + w, z ~ x^2 * Initial(x), y ~ output + v[2]], t, [x; z; y; w; collect(v)], [Initial(x)])
        StateEstimationProblem(model, [v[1], v[2]], [y]; disturbance_inputs = [w], df, dg, discretization, Ts, split)
    end
    for args in ((-x, Initial(x)*x), (-x, z), (-x + z, x), (-x + w*Initial(x), x))
        @test_throws "split = true" initial_problem(args...; split = false)
    end
    @test_throws "split = true" EstimatedOutput(ekf, initial_problem(-x, x; split = false), z)

    prob = initial_problem(-x + z, z; split = true)
    p = ModelingToolkit.setp_oop(prob.iosys, [Initial(x)])(prob.p, [3.0])
    args = SA[5.0], SA[0.1, 0.2], p, 0.0
    @test prob.f_cont(args...) ≈ [-5 + 25*3 + 0.1]
    @test prob.g(args...) ≈ EstimatedOutput(ekf, prob, prob.outputs)(args...) ≈ [25*3 + 0.2]
end

@testset "compiled model with additional inputs" begin
    @parameters a=1.0
    @variables x(t)=0 u(t) w(t) y(t)
    @named model = System([D(x) ~ -a*x + u + w, y ~ x], t, [x, u, w, y], [a])
    compiled = mtkcompile(model; inputs = [u, w], outputs = [y], split = false)
    @test_throws "compiled with the inputs (u(t), w(t))" StateEstimationProblem(compiled, [u], [y]; disturbance_inputs = Num[], df, dg, discretization, Ts)
end

@testset "dimension of the noise distributions" begin
    noise(n) = SimpleMvNormal(SMatrix{n,n}(1.0I(n)))
    make(ds = disturbance_inputs; df = df, dg = dg) = StateEstimationProblem(cmodel, inputs, outputs; disturbance_inputs = ds, df, dg, discretization, Ts)
    @test_throws "`df` has dimension 2, but the number of disturbance inputs is 1" make(; df = noise(2))
    @test_throws "`dg` has dimension 2, but the number of outputs is 1" make(; dg = noise(2))
    @test_throws "`df` has dimension 2" remake(prob; df = noise(2))
    @test_throws "`dg` has dimension 2" remake(prob; dg = noise(2))
    @test_throws "has size (1, 2)" remake(prob; df = SimpleMvNormal(SA[0.0], SA[1.0 1.0]))
    @test remake(prob; df = SimpleMvNormal(SA[0.0], 1.0I)) isa StateEstimationProblem
end

@testset "noise covariance of the ExtendedKalmanFilter" begin
    @variables x1(t)=0.5 x2(t)=0 x3(t)=0 u(t) w(t) y(t)
    @parameters a=2.0
    xs = [x1, x2, x3]
    function noise_problem(eqs, y1 = x1)
        @named m = System([eqs; y ~ y1], t, [xs; u; w; y], [a])
        StateEstimationProblem(m, [u], [y]; disturbance_inputs = [w], df, dg, discretization, Ts = 0.5, σ0 = 0.1)
    end
    # The disturbance does not affect x3, which enters nonlinearly
    constant = noise_problem([D(x1) ~ x2 + sin(x3)*u, D(x2) ~ -a*x1 + w, D(x3) ~ -x3^3])
    @test get_filter(constant, ExtendedKalmanFilter).R1 isa SMatrix{3,3}
    # Dependence on the state, the input and time, direct or during the sample interval
    for eqs in ([D(x1) ~ x2, D(x2) ~ -sin(x1) + w, D(x3) ~ -x3 + u],
                [D(x1) ~ -u*x1 + w, D(x2) ~ -x2, D(x3) ~ -x3],
                [D(x1) ~ -x1 + t*w, D(x2) ~ -x2, D(x3) ~ -x3 + u],
                [D(x1) ~ -x1 + x3*w, D(x2) ~ -x2, D(x3) ~ -x3 + u])
        varying = noise_problem(eqs)
        kf = get_filter(varying, ExtendedKalmanFilter)
        args = varying.d0.μ .+ 0.3, SA[2.0], varying.p, 1.0
        Bw = ForwardDiff.jacobian(w -> varying.f(args..., w), SA[0.0])
        @test kf.R1(args...) ≈ Bw*R1*Bw'
        @test (@inferred kf.R1(args...)) isa SMatrix{3,3}
        @test get_filter(varying, ExtendedKalmanFilter; constant_R1 = true).R1 isa SMatrix
        @test get_filter(constant, ExtendedKalmanFilter; constant_R1 = false).R1 isa Function
    end
end

@testset "linear measurement model of the UnscentedKalmanFilter" begin
    @variables x1(t)=0.5 x2(t)=0 u(t) w(t) y(t)
    @parameters a=2.0
    output_problem(y1; kwargs...) = (@named m = System([D(x1) ~ x2, D(x2) ~ -sin(x1) + u + w, y ~ y1], t, [x1, x2, u, w, y], [a]);
        StateEstimationProblem(m, [u], [y]; disturbance_inputs = [w], df, dg, discretization, Ts, σ0 = 0.5, kwargs...))
    us = [SA[sin(k)] for k in 1:20]; ys = [SA[cos(0.1k)] for k in 1:20]
    for y1 in (x1 + 2x2, a*x1 - a^2*u), kwargs in ((;), (; static = false), (; split = true))
        linear = output_problem(y1; kwargs...)
        kf = get_filter(linear, UnscentedKalmanFilter)
        kfs = get_filter(linear, UnscentedKalmanFilter; innovation = -) # Sigma points
        @test kf.measurement_model isa LinearMeasurementModel
        @test kfs.measurement_model isa UKFMeasurementModel
        args = [0.1, 0.2], SA[0.3], linear.p, 0.0
        @test kf.measurement_model(args...) ≈ linear.g(args...)
        @test forward_trajectory(kf, us, ys).ll ≈ forward_trajectory(kfs, us, ys).ll
    end
    for y1 in (sin(x1), u*x1, x1 + 1, x1 + u^2, x1 + t)
        @test get_filter(output_problem(y1), UnscentedKalmanFilter).measurement_model isa UKFMeasurementModel
    end
end

@testset "linear" begin
    @info "Testing linear"
    include("test_linear.jl")
end

@testset "DirectionalMUKF" begin
    @info "Testing DirectionalMUKF"
    include("test_directional.jl")
end

@testset "remake and parameter estimation" begin
    @info "Testing remake and parameter estimation"
    include("test_remake.jl")
end

# end
