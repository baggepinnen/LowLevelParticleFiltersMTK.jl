using LowLevelParticleFiltersMTK
using LowLevelParticleFilters
using LowLevelParticleFilters: SimpleMvNormal
using ModelingToolkit
using Test
using Plots
using StaticArrays
using LinearAlgebra

# @testset "LowLevelParticleFiltersMTK.jl" begin
t = ModelingToolkit.t_nounits
D = ModelingToolkit.D_nounits

@component function SimpleSys(; name)
    pars = @parameters begin
        a = 1.0
    end

    vars = @variables begin
        x(t) = 0
        u(t) = 0
        y(t)
        w(t), [disturbance = true, input = true]
    end

    equations = [
        D(x) ~ -a*x + u + w # Explicitly encode where dynamics noise enters the system with w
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


Ts = 0.1

for parametricA = (true, ),
    parametricB = (true, false),
    parametricC = (true, false),
    parametricD = (true, false),
    parametricR1 = (true, false),
    parametricR2 = (true, false),
    discretize = (true, false), split = (false)
    
    kf, x_sym, ps, iosys = KalmanFilter(cmodel, inputs, outputs; disturbance_inputs, R1, R2, Ts, split,
    parametricA, parametricB, parametricC, parametricD, parametricR1, parametricR2, discretize)
    @test kf.Ts == Ts

    u = [randn(1) for _ in 1:100]

    # @show parametricA parametricB parametricC parametricD parametricR1 parametricR2 discretize split
    # println()

    x,u,y = simulate(kf, u, dynamics_noise=true, measurement_noise=true, sample_initial=true)


    fsole = forward_trajectory(kf, u, y)
    if discretize # result is nonsense if not discretized, so we just test that it runs
        @test sum(abs2, reduce(hcat, x .- fsole.xt)) / length(u) < 0.2
    end
end



using Plots
plot(fsole, size=(1000, 1000))
plot!(fsole.t, reduce(hcat, x)')

@testset "parametric matrices with split = true" begin
    @parameters a=2.0 b=3.0
    @variables x(t)=4 z(t)=0 u(t) w(t) y(t)
    @named linear = System([D(x) ~ -a*x + z + b*u + 2w, D(z) ~ -b*z + a*w, y ~ Initial(x)*x + b*u + a*w], t, [x, z, u, w, y], [a, b, Initial(x)])
    parametric = (; parametricA = true, parametricB = true, parametricC = true, parametricD = true, parametricR1 = true, parametricR2 = true)
    filter(; kwargs...) = KalmanFilter(complete(linear), [u], [y]; disturbance_inputs = [w], R1, R2, Ts, parametric..., kwargs...)
    @test_throws "split = true" filter(split = false)
    for discretize in (false, true), init in (false, true)
        (; kf, x_sym, iosys) = filter(; discretize, init)
        order = [findfirst(isequal(v), x_sym) for v in (x, z)] # The order of x and z in the state
        p2 = ModelingToolkit.setp_oop(iosys, [a, b, Initial(x)])(kf.p, [5.0, 6.0, 7.0])
        for (p, (a, b, x0)) in ((kf.p, (2, 3, 4)), (p2, (5, 6, 7)))
            args = SA[0.1, 0.2], SA[0.3], p, 0.0
            AB = [-a 1 b; 0 -b 0; 0 0 0]
            discretize && (AB = exp(Ts*AB))
            Bw = [2; a;;]
            @test kf.A(args...)[order, order] ≈ AB[1:2, 1:2]
            @test kf.B(args...)[order, :] ≈ AB[1:2, 3:3]
            @test kf.C(args...)[:, order] ≈ [x0 0]
            @test kf.D(args...) ≈ [b;;]
            @test kf.R1(args...)[order, order] ≈ Bw*R1*Bw'
            @test kf.R2(args...) ≈ R2 + a^2*R1
        end
    end

    # Matrices that are not parametric are evaluated at the initial values. A and B are then those of the continuous-time system
    (; kf, x_sym) = KalmanFilter(complete(linear), [u], [y]; disturbance_inputs = [w], R1, R2, Ts, pmap = [a => 5], x0map = [x => 7, z => 0])
    order = [findfirst(isequal(v), x_sym) for v in (x, z)]
    @test kf.A[order, order] ≈ [-5 1; 0 -3]
    @test kf.B[order, :] ≈ [3; 0;;]
    @test kf.C[:, order] ≈ [7 0]
    @test kf.D ≈ [3;;]
    @test kf.R1[order, order] ≈ [2; 5;;]*R1*[2 5]
    @test kf.R2 ≈ R2 + 25*R1
    @named nonlinear = System([D(x) ~ -a*x^2 + u + w, y ~ x], t, [x, u, w, y], [a])
    (; kf) = @test_logs (:warn, r"matrix A depends on the state") match_mode=:any KalmanFilter(complete(nonlinear), [u], [y]; disturbance_inputs = [w], R1, R2, Ts, x0map = [x => 7])
    @test kf.A ≈ [-28;;]
    for c in (u, t)
        @named varying = System([D(x) ~ -c*x + u + w, y ~ x], t, [x, u, w, y], [])
        @test_throws "requires `parametricA = true`" KalmanFilter(complete(varying), [u], [y]; disturbance_inputs = [w], R1, R2, Ts)
    end

    # Elements of an array as inputs, and an initial state that is determined by an initialization equation
    @variables q(t) (v(t))[1:2]
    @named arrays = System([D(q) ~ -a*q + v[2] + w, y ~ v[1]*Initial(q)*q], t, [q; collect(v); w; y], [a, Initial(q)]; initialization_eqs = [q ~ 7])
    (; kf) = KalmanFilter(complete(arrays), [v[1], v[2]], [y]; disturbance_inputs = [w], R1, R2, Ts, parametric..., init = true)
    @test kf.x ≈ [7]
    @test kf.C(SA[0.1], SA[3.0, 5.0], kf.p, 0.0) ≈ [3*7;;]
end
