# Fewer sigma points with the DirectionalMUKF

The [`UnscentedKalmanFilter`](https://baggepinnen.github.io/LowLevelParticleFilters.jl/dev/api/) evaluates the dynamics in ``2(n_x + n_w) + 1`` sigma points, where ``n_x`` is the state dimension and ``n_w`` is the number of disturbance inputs. In many physical models, the state enters nonlinearly only through a few linear combinations of the state variables, such as the relative velocity in a friction model. The [`DirectionalMUKF`](https://baggepinnen.github.io/LowLevelParticleFilters.jl/dev/api/) uses sigma points only along the corresponding directions, and propagates the remaining part of the covariance as in a Kalman filter. This package determines the directions from the equations of the model, and the filter is used in the same way as the other filters.

## Example
Two masses are connected by a nonlinear spring, and one of them is subject to friction.
```@example DIRECTIONAL
using LowLevelParticleFiltersMTK, LowLevelParticleFilters, ModelingToolkit, SeeToDee, StaticArrays, LinearAlgebra, Statistics, Random
using LowLevelParticleFilters: SimpleMvNormal
using ModelingToolkit: t_nounits as t, D_nounits as D
Random.seed!(0)

@component function TwoMasses(; name)
    pars = @parameters m=1.0 k=2.0 d=0.1 kc=10.0
    vars = @variables x1(t)=0 x2(t)=0 v1(t)=0 v2(t)=0 F(t) u(t)=0 w(t) y(t)
    eqs = [
        F ~ k*(x1 - x2) + kc*(x1 - x2)^3
        D(x1) ~ v1
        D(x2) ~ v2
        m*D(v1) ~ -F - d*v1 + u + w
        m*D(v2) ~ F - d*v2 - 2tanh(5v2)
        y ~ x1
    ]
    System(eqs, t, vars, pars; name)
end

@named model = TwoMasses()
cmodel = complete(model)
Ts = 0.05
prob = StateEstimationProblem(model, [cmodel.u], [cmodel.y]; disturbance_inputs = [cmodel.w], Ts, σ0 = 0.3,
    df = SimpleMvNormal(SA[4.0;;]), dg = SimpleMvNormal(SA[0.01;;]),
    discretization = (f, Ts, x_inds, alg_inds, nu) -> SeeToDee.Rk4(f, Ts))
nothing # hide
```

The number of directions that enter nonlinearly is
```@example DIRECTIONAL
LowLevelParticleFiltersMTK.nonlinear_dimensions(prob)
```
i.e., the relative position and one velocity, while the state and the disturbance input together have dimension 5. The output is linear, for which the value is 0.

We create the filter in two different ways. The first uses the same discretized dynamics as the `UnscentedKalmanFilter`. In the second, the integrator `SeeToDee.StrangSplitting` is applied to the linear and the nonlinear part of the model, which results in discrete-time dynamics with exactly the same number of nonlinear directions as the continuous-time dynamics, and does not require any Jacobian.
```@example DIRECTIONAL
filters = (
    ukf               = get_filter(prob, UnscentedKalmanFilter),
    ekf               = get_filter(prob, ExtendedKalmanFilter),
    directional       = get_filter(prob, DirectionalMUKF),
    directional_split = get_filter(prob, DirectionalMUKF; discretization = SeeToDee.StrangSplitting),
)

u = [SA[3sign(sin(0.05k))] for k in 1:5000]
x, _, y = simulate(filters.ukf, u)

map(filters) do kf
    sol = forward_trajectory(kf, u, y)
    (rmse = sqrt(mean(sum(abs2, a - b) for (a, b) in zip(sol.xt, x))), loglik = sol.ll)
end
```

The splitting method requires fewer calculations per step than the default, but it is of second order, while `Rk4` is of fourth order. The default is preferable if the splitting method is not sufficiently accurate for the chosen sample interval, e.g., for weakly damped systems with stiff nonlinear springs. `SeeToDee.ExponentialEuler` requires even fewer calculations, but is of first order only.

The solution can be wrapped in a [`StateEstimationSolution`](@ref) for symbolic indexing
```@example DIRECTIONAL
sol = StateEstimationSolution(forward_trajectory(filters.directional_split, u, y), prob)
sol[cmodel.F, dist = true][end]
```

## Supported models
The equations are written on the form
```math
\dot x = A x + c(u, p, t) + B_w w + B φ(V^T x + W^T w, u, p, t)
```
The arguments of ``φ`` are the largest subexpressions that are affine in the state and the disturbance inputs and occur in nonlinear functions, products or conditions. No assumption is made about the functions, and the result does not depend on the values of the state. The following applies:
- Models with algebraic equations, functions of complete arrays that contain state variables, and problems constructed with `split = true`, are not supported and result in an `UnsupportedModelError`.
- Algebraic equations that are linear in the algebraic variables are by default solved as a part of the dynamics, see the argument `inline_linear_sccs` of [`StateEstimationProblem`](@ref). This is common for mechanical models, where the accelerations are determined by a mass matrix. If the matrix of the linear system depends on parameters only, the solution is a linear function of the right-hand side, and a linear model remains linear. If the matrix depends on the state or the disturbance inputs, the solution is nonlinear, and for systems that are solved numerically, the directions of the matrix elements and of the right-hand side are included. A matrix that depends on inputs or time is treated in the same way, unless `input_dependent_A = true`, for which the solution is included in the linear part.
- Products of state variables and functions of inputs or time are treated as nonlinear by default, see the argument `input_dependent_A`.
- Expressions are not simplified. A linear expression that is written as a nonlinear one, such as `(x + 1)^2 - x^2`, is treated as nonlinear.
- Differentiation with ForwardDiff with respect to parameters that enter ``A`` is supported with the default discretization. With `SeeToDee.StrangSplitting` and `SeeToDee.ExponentialEuler`, it requires a method of the matrix exponential for dual numbers, see the [documentation of SeeToDee](https://baggepinnen.github.io/SeeToDee.jl/dev/partially_linear/).
- Static arrays are used if the problem is created with `static = true`, which is the default. For models with a large state dimension, use `static = false` to reduce the compilation time. The execution time per step is then longer, in particular for `SeeToDee.StrangSplitting`.
- A model that is nonlinear in all directions is supported, but the number of sigma points is then the same as for the `UnscentedKalmanFilter`.

See [`get_filter`](@ref) for all options.
