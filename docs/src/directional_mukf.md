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

We compare four filters: an `UnscentedKalmanFilter`, an `ExtendedKalmanFilter`, and two variants of the `DirectionalMUKF` that differ in how the dynamics are discretized:
- `directional` uses the discretization that was selected when `prob` was created, `Rk4`, like the first two filters. This is the default.
- `directional_split` uses the integrator `SeeToDee.StrangSplitting` instead, which is selected by the argument `discretization`.

The section [Discretization and approximate directions](@ref) describes the difference between the two variants and how to choose between them.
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

## Discretization and approximate directions
The discretization determines whether the directions (linear combinations of the state) are exact or approximate. It is selected by the argument `discretization` of `get_filter`:

| Filter | Order | Directions |
|--------|-------|------------|
| `get_filter(prob, DirectionalMUKF)`, with `Rk4` as the discretization of `prob` | 4 | Approximate |
| `get_filter(prob, DirectionalMUKF; discretization = SeeToDee.StrangSplitting)` | 2 | Exact |
| `get_filter(prob, DirectionalMUKF; discretization = SeeToDee.ExponentialEuler)` | 1 | Exact |

`StrangSplitting` and `ExponentialEuler` integrate the linear and the nonlinear part of the model separately, and the discrete-time dynamics have the same number of nonlinear directions as the continuous-time dynamics. `Rk4`, like most integrators, evaluates the nonlinear functions several times during the sample interval, and the discrete-time dynamics therefore, in general, depend nonlinearly on more directions than the continuous-time dynamics. The default is to use the same number of directions as in continuous time, computed for the center of the sample interval. The neglected part of the nonlinearity is propagated using the Jacobian, as in an `ExtendedKalmanFilter`, and in general decreases quadratically with the sample interval if this is small compared to the time constants of the dynamics.

- Use the default if accurate integration is important, e.g., for weakly damped systems with stiff nonlinear springs or long sample intervals.
- Use `SeeToDee.StrangSplitting` if it is sufficiently accurate for the chosen sample interval. It requires fewer calculations per step, since no Jacobian is computed. `SeeToDee.ExponentialEuler` requires even fewer calculations, but is often not sufficiently accurate.

### Stability and accuracy of the split
`StrangSplitting` and `ExponentialEuler` integrate the linear part exactly, but the nonlinear part ``φ`` by an explicit method. A term of ``φ`` with a time constant that is short compared to the sample interval results in inaccurate or unstable discrete-time dynamics, also if the model is stable. The division is determined by the form of the equations, and the following linear terms are included in ``φ``:
- Terms computed by a registered function of the state, such as `resistance(motor, i)*i`, since no assumption is made about the function.
- Products of a state variable and a function of an input or time, such as a decay rate that depends on the position of a valve, if `input_dependent_A = false`.

Compare one step of the discrete-time dynamics, `kf.dynamics(x, u, p, t, w)`, to that of an accurate integrator, such as `prob.f` for `Rk4` with a small step size, for representative states and inputs. If the difference is not small compared to the standard deviation of the dynamics noise, the alternatives are
- the default discretization, with an integrator that is accurate for the sample interval, e.g., `SeeToDee.Rk4(f, Ts; supersample)`,
- `input_dependent_A = true`, if the decay rate depends on an input,
- the argument `nominal`, which includes the linearization of ``φ`` at a nominal point in the linear part, and
- to write the linear term explicitly in the model, e.g., `R*i + f(i)` with a parameter `R`.

The example below has a time constant that is one tenth of the sample interval.
```@example DIRECTIONAL
decay(x) = 10x + 0.1sin(x)
@register_symbolic decay(x)
@variables z(t)=1 r(t) n(t) yz(t)
@named stiff = System([D(z) ~ r - decay(z) + n, yz ~ z], t)
cs = complete(stiff)
prob_stiff = StateEstimationProblem(stiff, [cs.r], [cs.yz]; disturbance_inputs = [cs.n], Ts = 1.0,
    df = SimpleMvNormal(SA[0.01;;]), dg = SimpleMvNormal(SA[0.01;;]),
    discretization = (f, Ts, x_inds, alg_inds, nu) -> SeeToDee.Rk4(f, Ts; supersample = 20))
step(; kwargs...) = get_filter(prob_stiff, DirectionalMUKF; discretization = SeeToDee.StrangSplitting, kwargs...).dynamics(SA[1.0], SA[1.0], prob_stiff.p, 0.0, SA[0.0])
(accurate = prob_stiff.f(SA[1.0], SA[1.0], prob_stiff.p, 0.0), split = step(), split_nominal = step(nominal = (x = SA[0.5], u = SA[1.0])))
```

### Estimated directions

The function [`estimate_nonlinear_directions`](https://baggepinnen.github.io/LowLevelParticleFilters.jl/dev/api/) of LowLevelParticleFilters computes the most significant directions of the discrete-time dynamics, and the significance of each, from the solution of a filter. Here, we use the solution of the `UnscentedKalmanFilter`. The solution of a `DirectionalMUKF` with the default discretization can also be used. The solution of an `ExtendedKalmanFilter` is not suitable, since the resulting directions do not include the disturbance inputs.
```@example DIRECTIONAL
estimate = estimate_nonlinear_directions(forward_trajectory(filters.ukf, u, y))
estimate.neglected
```
Element `r` is the part of the nonlinearity that is neglected if the `r` most significant directions are used. If the value for the number of directions given by `nonlinear_dimensions` is not small, use a shorter sample interval or additional directions. In this example, two directions are sufficient. The value refers to the estimated directions, which may differ from the default ones. To verify the default directions, compare the result to that of a filter with the estimated directions.

The estimated directions are passed to the filter using the argument `V`, which can also be a function `V(x, u, p, t)` or be combined with the argument `discretization`. This makes it possible to use more directions than the default, or fewer, if some of the nonlinearities are insignificant for the uncertainty at hand. The number of directions is determined by the argument `tol` or `nxn` of `estimate_nonlinear_directions`.
```@example DIRECTIONAL
kf = get_filter(prob, DirectionalMUKF; estimate.V)
sol = forward_trajectory(kf, u, y)
(nxn = size(kf.V, 2), rmse = sqrt(mean(sum(abs2, a - b) for (a, b) in zip(sol.xt, x))), loglik = sol.ll)
```
The result is close to that of the default directions above.

The estimated directions are valid only for the operating points and the covariance matrices of the solution. A saturation or a branch that is not active for any of the states sampled by `estimate_nonlinear_directions` is not detected, in contrast to the directions that are determined from the equations. If no nonlinearity is detected, `V` has no columns and cannot be used, an `ExtendedKalmanFilter` is then a suitable choice.

## Symbolic indexing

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
- Models with algebraic equations, and functions of complete arrays that contain state variables, are not supported and result in an `UnsupportedModelError`.
- Struct-valued parameters require `split = true`. A registered function with such an argument is treated as a nonlinear function of its arguments that depend on the state. The value returned by a function of the state must be a number.
- Algebraic equations that are linear in the algebraic variables are by default solved as a part of the dynamics, see the argument `inline_linear_sccs` of [`StateEstimationProblem`](@ref). This is common for mechanical models, where the accelerations are determined by a mass matrix. If the matrix of the linear system depends on parameters only, the solution is a linear function of the right-hand side, and a linear model remains linear. If the matrix depends on the state or the disturbance inputs, the solution is nonlinear, and for systems that are solved numerically, the directions of the matrix elements and of the right-hand side are included. A matrix that depends on inputs or time is treated in the same way by default, and in the same way as a matrix that depends on parameters only if `input_dependent_A = true`.
- Products of state variables and functions of inputs or time are treated as nonlinear by default, see the argument `input_dependent_A`.
- Expressions are not simplified. A linear expression that is written as a nonlinear one, such as `(x + 1)^2 - x^2`, is treated as nonlinear.
- Differentiation with ForwardDiff with respect to parameters that enter ``A`` is supported with the default discretization. With `SeeToDee.StrangSplitting` and `SeeToDee.ExponentialEuler`, it requires a method of the matrix exponential for dual numbers, see the [documentation of SeeToDee](https://baggepinnen.github.io/SeeToDee.jl/dev/partially_linear/).
- Static arrays are used if the problem is created with `static = true`, which is the default. For models with a large state dimension, use `static = false` to reduce the compilation time. The execution time per step is then longer, in particular for `SeeToDee.StrangSplitting`.
- A model that is nonlinear in all directions is supported, but the number of sigma points is then the same as for the `UnscentedKalmanFilter`.

See [`get_filter`](@ref) for all options.
