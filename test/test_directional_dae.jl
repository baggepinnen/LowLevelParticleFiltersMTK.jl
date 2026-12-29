module DirectionalMUKFAlgebraicTests
using LowLevelParticleFiltersMTK, LowLevelParticleFilters, ModelingToolkit, SeeToDee, SimpleNonlinearSolve, StaticArrays, LinearAlgebra, ForwardDiff, Plots, Random, Statistics, Test
using LowLevelParticleFiltersMTK: partially_linear_model, nonlinear_dimensions
using LowLevelParticleFilters: SimpleMvNormal, scimlbase_solver
using ModelingToolkit: t_nounits as t, D_nounits as D
Random.seed!(0)

cov_matrix(n, σ2) = SMatrix{n,n}(σ2*I(n))
rk4(f, Ts, args...) = SeeToDee.Rk4(f, Ts)
function problem(sys, inputs, outputs, disturbance_inputs; discretization = rk4, kwargs...)
    StateEstimationProblem(sys, inputs, outputs; disturbance_inputs, discretization, Ts = 0.1, σ0 = 0.3,
        df = SimpleMvNormal(cov_matrix(length(disturbance_inputs), 0.1)), dg = SimpleMvNormal(cov_matrix(length(outputs), 1e-3)), kwargs...)
end

# The solution of z + z^3 = r
cubic(r) = (s = sqrt(r^2/4 + 1/27); cbrt(r/2 + s) + cbrt(r/2 - s))
@register_symbolic cubic(r::Real)::Real

positive_log(x) = log(x) # log of Base throws a DomainError for negative numbers
@register_symbolic positive_log(x::Real)::Real

@component function Cubic(; name, explicit = false)
    pars = @parameters k=1.0
    vars = @variables a(t)=1.0 b(t)=0.5 c(t)=0 z(t) [guess = 0.6] q(t) [guess = 0.2] u(t) w(t) wb(t) y(t) yc(t)
    solution(v, r) = explicit ? v ~ cubic(r) : 0 ~ v + v^3 - r
    eqs = [
        D(a) ~ -z - 0.2sin(c) + w
        D(b) ~ -b + q + wb
        D(c) ~ a - c
        solution(z, k*(a - 2b) + u)
        solution(q, z + 0.1b)
        y ~ z + a
        yc ~ c
    ]
    System(eqs, t, vars, pars; name)
end
@named dae = Cubic()
@named ode = Cubic(; explicit = true)
const inputs = [SA[2.0sign(sin(0.3k))] for k in 1:100]
cubic_problem(sys; kwargs...) = (s = complete(sys); (problem(sys, [s.u], [s.y, s.yc], [s.w, s.wb]; kwargs...), s))
gradient(prob, s, y) = ForwardDiff.derivative(k -> loglik(get_filter(remake(prob; p = parameter_setter(prob, [s.k])([k])), DirectionalMUKF), inputs, y), 1.0)

step!(kf, u, y) = (correct!(kf, u, y); predict!(kf, u); nothing)
allocations(kf, u, y) = (foreach(_ -> step!(kf, u, y), 1:3); @allocated step!(kf, u, y))

@testset "comparison to the explicit solution" begin
    (pd, sd), (po, so) = cubic_problem(dae), cubic_problem(ode)
    @test (pd.na, po.na) == (2, 0)
    @test length(partially_linear_model(pd).algebraic.blocks) == 2
    @test nonlinear_dimensions(pd) == nonlinear_dimensions(po) == (dynamics = 3, outputs = 1)
    xs, _, y = simulate(get_filter(po, UnscentedKalmanFilter), inputs)
    @test isequal(pd.state[pd.x_inds], po.state)
    for discretization in (nothing, SeeToDee.StrangSplitting, SeeToDee.ExponentialEuler), static in (true, false)
        kd, ko = (get_filter(static ? prob : cubic_problem(sys; static)[1], DirectionalMUKF; discretization) for (prob, sys) in ((pd, dae), (po, ode)))
        sold, solo = forward_trajectory(kd, inputs, y), forward_trajectory(ko, inputs, y)
        @test sold.ll ≈ solo.ll rtol = 1e-10
        static || continue
        @test allocations(kd, inputs[1], y[1]) == 0
        # The state of the filter does not contain the algebraic variables, but they are available through symbolic indexing
        @test length(kd.x) == 3
        ed, eo = StateEstimationSolution(sold, pd), StateEstimationSolution(solo, po)
        @test ed[sd.a] ≈ eo[so.a]
        @test ed[sd.q] ≈ eo[so.q]
        @test mean(ed[sd.z*sd.a, dist = true][end]) ≈ mean(eo[so.z*so.a, dist = true][end])
        @test cov(ed[sd.z, dist = true][end]) ≈ cov(eo[so.z, dist = true][end])
        @test length(ed[sd.z, Nsamples = 5]) == length(y)
        @test (plot(ed); plot(sold); true)
        @test length(simulate(kd, inputs)[1][1]) == 3
    end
    @test gradient(pd, sd, y) ≈ gradient(po, so, y) rtol = 1e-8

    # A solver provided by the user, a DAE integrator as the discretization, and the DAEUnscentedKalmanFilter for the same problem
    constraint_solver = scimlbase_solver(SimpleNewtonRaphson(); abstol = 1e-12)
    ll = loglik(get_filter(pd, DirectionalMUKF), inputs, y)
    @test loglik(get_filter(pd, DirectionalMUKF; constraint_solver), inputs, y) ≈ ll rtol = 1e-8
    trapezoidal(f, Ts, x_inds, a_inds, nu) = SeeToDee.Trapezoidal(f, Ts, x_inds, a_inds, nu; inplace = false)
    @test loglik(get_filter(cubic_problem(dae; discretization = trapezoidal)[1], DirectionalMUKF), inputs, y) ≈ ll rtol = 1e-2
    # split = true
    @test loglik(get_filter(cubic_problem(dae; split = true)[1], DirectionalMUKF), inputs, y) ≈ ll rtol = 1e-10
    @test_throws "no algebraic equations" get_filter(po, DirectionalMUKF; constraint_solver)
end

@testset "coupled equations and equations of the output" begin
    @variables a(t)=1.0 b(t)=0.5 z1(t) [guess = 0.5] z2(t) [guess = 0.5] v(t) [guess = 0.0] u(t) w(t) y(t)
    # z1 and z2 are coupled, v occurs only in the output and depends on the disturbance only through the state
    @named model = System([D(a) ~ -a + u + w, D(b) ~ -b + 0.1z1, 0 ~ z1 + z1^3 + 0.5sin(z2) - a, 0 ~ z2 + z2^3 - 0.5sin(z1) - b, 0 ~ v + exp(v) - a - b, y ~ v], t)
    s = complete(model)
    prob = problem(model, [s.u], [s.y], [s.w])
    @test sort([length(block.inds) for block in partially_linear_model(prob).algebraic.blocks]) == [1, 2]
    @test nonlinear_dimensions(prob) == (dynamics = 2, outputs = 1)
    kf = get_filter(prob, DirectionalMUKF)
    x, _, ys = simulate(kf, inputs)
    sol = StateEstimationSolution(forward_trajectory(kf, inputs, ys), prob)
    for residual in (s.z1 + s.z1^3 + 0.5sin(s.z2) - s.a, s.z2 + s.z2^3 - 0.5sin(s.z1) - s.b, s.v + exp(s.v) - s.a - s.b)
        @test maximum(abs, sol[residual]) < 1e-12
    end
end

@testset "noise, array variables and several solutions" begin
    @variables a(t)=0.0 (z(t))[1:2] [guess = [1.0, 0.0]] u(t) w(t) wz(t) y(t)
    # z[1] = a ± 1, where the initial value determines the solution. The second equation is independent of the first one
    model(output; noise = 0) = @named m = System([D(a) ~ 1 + w + 0z[1], 0 ~ (z[1] - a)^2 - 1 + noise, 0 ~ z[2] + z[2]^3 - u, y ~ output], t)
    m = model(z[1])
    s = complete(m)
    prob = problem(m, [s.u], [s.y], [s.w]; x0map = [s.a => 0.0, s.z[1] => 1.0, s.z[2] => 0.0], split = true)
    @test length.(getfield.(partially_linear_model(prob).algebraic.blocks, :inds)) == (1, 1)
    @test length(partially_linear_model(prob).outputs.φ.eqs.blocks) == 1
    # The uncertainty of the state is small compared to the distance between the solutions
    prob = remake(prob; d0 = SimpleMvNormal(prob.d0.μ, 1e-4prob.d0.Σ), df = SimpleMvNormal(1e-4prob.df.Σ))
    kf = get_filter(prob, DirectionalMUKF)
    sol = StateEstimationSolution(forward_trajectory(kf, fill(SA[1.0], 31), [SA[0.1k + 1] for k in 0:30]), prob)
    @test sol[s.z[1]] ≈ sol[s.a] .+ 1
    @test sol[s.z[1], inds = 31:31] ≈ sol[s.z[1]][31:31]
    @test LowLevelParticleFiltersMTK.EstimatedOutput(kf, prob, s.z[1])(sol.xt[31], SA[1.0]) ≈ sol[s.z[1]][31]
    other = remake(prob; d0 = SimpleMvNormal(ifelse.(prob.d0.μ .== 1, -1.0, prob.d0.μ), prob.d0.Σ))
    @test partially_linear_model(other).outputs(SA[0.0], SA[1.0], prob.p, 0.0) ≈ [-1]
    # A disturbance input in an equation that is required for the output
    m = model(z[1]; noise = wz)
    s = complete(m)
    @test_throws "outputs depend on the disturbance" get_filter(problem(m, [s.u], [s.y], [s.w, s.wz]; split = true), DirectionalMUKF)
end

@testset "solution of the algebraic equations" begin
    @variables a(t)=1.0 z(t) [guess = -40.0] u(t) w(t) y(t)
    model(residual) = @named m = System([D(a) ~ -0.1a + u + w, 0 ~ residual(z, a), y ~ z], t)
    function filter_for(residual)
        m = model(residual)
        s = complete(m)
        prob = problem(m, [s.u], [s.y], [s.w])
        get_filter(prob, DirectionalMUKF), prob, s
    end
    value((kf, prob, s)) = StateEstimationSolution(forward_trajectory(kf, [SA[0.0]], [SA[3.0]]), prob)[[s.a, s.z]][1]
    a1, z1 = value(filter_for((z, a) -> atan(20(z - 3a))))
    @test z1 ≈ 3a1
    a1, z1 = value(filter_for((z, a) -> z + 1e6(exp(z) - exp(a))))
    @test z1 + 1e6exp(z1) ≈ 1e6exp(a1)
    # No solution, also if the residual changes sign at a discontinuity
    @test_throws "could not be solved for the variables" value(filter_for((z, a) -> z^2 + 1 + a^2))
    @test_throws "could not be solved for the variables" value(filter_for((z, a) -> 1/(z - a)))
    @test_throws "could not be solved for the variables" value(filter_for((z, a) -> z - a + ifelse(z > a, 1.0, -1.0)))
    # A registered function that is not defined for all points that are evaluated by the solver
    a1, z1 = value(filter_for((z, a) -> positive_log(z + 41) - 3 + 0*a))
    @test z1 ≈ exp(3) - 41
    # The derivative is not defined at the solution, which is equal to the initial guess
    kf, = filter_for((z, a) -> (z + 40)^3 - a^3)
    @test_throws "derivatives of the algebraic variables" ForwardDiff.derivative(a -> kf.measurement(SA[a], SA[0.0], kf.p, 0.0)[1], 0.0)
    # The result of an inaccurate solver is refined
    _, prob, s = filter_for((z, a) -> z + z^3 - a)
    a1, z1 = value((get_filter(prob, DirectionalMUKF; constraint_solver = (f, z0) -> z0 .* 0), prob, s))
    @test z1 + z1^3 ≈ a1
    @test_throws "could not be solved for the variables" value((get_filter(prob, DirectionalMUKF; constraint_solver = (f, z0) -> z0 .* NaN), prob, s))
end

end
