# ==============================================================================
## Structure of the dynamics and the outputs
# ==============================================================================
# The dynamics are written on the form
#     ẋ = A x + c(u, p, t) + Bw w + B φ(L*[x; w], u, p, t)
# where A, B, Bw and L depend on parameters only. The rows of L are obtained from the largest subexpressions that are affine in [x; w] and occur inside nonlinear functions, conditions and
# products. The outputs are treated in the same way.
# Symbolics.semilinear_form is not used, since it expands polynomials: (x₁ - x₂)^3 depends on a single linear combination of
# x₁ and x₂, while the expanded form depends on both

"""
    UnsupportedModelError(reason)

The structure required by a filter could not be determined for a model. The `UnscentedKalmanFilter` does not rely on any structure of the model.
"""
struct UnsupportedModelError <: Exception
    reason::String
end
Base.showerror(io::IO, e::UnsupportedModelError) = print(io, "UnsupportedModelError: ", e.reason, " Consider using an UnscentedKalmanFilter, which does not require any particular structure of the model.")

unsupported(reason) = throw(UnsupportedModelError(reason))

# Functions (z, u, p, t) and (u, p, t) that evaluate the terms of h(z, u, p, t) = M z + c + B φ(L z, u, p, t)
struct PartiallyLinearFunction{MT,CT,BT,LT,FT,DT}
    M::MT
    c::CT
    B::BT
    L::LT
    φ::FT
    D::DT # A function if φ = 0 and c = D u, where D depends on parameters only, otherwise nothing
end

(f::PartiallyLinearFunction)(z, u, p, t) = f.M(u, p, t) * z + f.c(u, p, t) + f.B(u, p, t) * f.φ(f.L(u, p, t) * z, u, p, t)

_unwrap(e) = Symbolics.unwrap(e)
_is_zero(e) = isequal(SymbolicUtils.unwrap_const(_unwrap(e)), 0)

# Whether a predicate holds for any subexpression. The result is stored for each subexpression, since they may be shared
struct AnySubexpression{F} <: Function
    predicate::F
    results::Dict{Any,Bool}
end
AnySubexpression(predicate) = AnySubexpression(predicate, Dict{Any,Bool}())
function (s::AnySubexpression)(e)
    e = SymbolicUtils.unwrap_const(_unwrap(e))
    e isa AbstractArray && return any(s, e)
    e isa Symbolics.SymbolicT || return false
    get!(s.results, e) do
        s.predicate(e) || SymbolicUtils.iscall(e) && any(s, SymbolicUtils.arguments(e))
    end
end

# A reference to a complete array contains its elements
function depends_on(variables)
    set = Set{Symbolics.SymbolicT}([variables; [SymbolicUtils.arguments(v)[1] for v in variables if _is_array_element(v)]])
    AnySubexpression(in(set))
end

# The solution of A*x = b, where the arguments are the elements of A in column-major order followed by those of b. The
# minimum-norm least-squares solution is returned if A is singular, in the same way as by the function used by mtkcompile
@generated function solve_linear_system(args::Vararg{Real,N}) where N
    n = isqrt(N)
    T = float(promote_type(args...))
    quote
        A = SMatrix{$n,$n,$T}($((:(args[$i]) for i in 1:n^2)...))
        b = SVector{$n,$T}($((:(args[$i]) for i in n^2+1:N)...))
        F = lu(A; check = false)
        pivots = abs.(diag(F.U))
        issuccess(F) && minimum(pivots) > $n * eps($T) * maximum(pivots) ? F \ b : pinv(A) * b
    end
end

function _solution(A, b)
    args = Symbolics.SArgsT(_unwrap.([vec(A); b]))
    Symbolics.STerm(solve_linear_system, args; type = Vector{Real}, shape = SymbolicUtils.ShapeVecT((1:length(b),)))
end
_is_call(e, op) = e isa Symbolics.SymbolicT && SymbolicUtils.iscall(e) && SymbolicUtils.operation(e) === op
_is_solution_element(e) = _is_call(e, getindex) && _is_call(SymbolicUtils.arguments(e)[1], solve_linear_system)

"""
Replace the linear systems of equations that `mtkcompile` solves numerically as a part of the dynamics (`inline_linear_sccs = true`). Elements of a solution appear as `getindex(safe_ldiv(A, b), i)`, where `A` and `b` are written to work arrays. These are replaced by calls to `solve_linear_system` with the elements of `A` and `b` as arguments.
"""
function replace_linear_solves(e, results)
    e = _unwrap(e)
    e isa Symbolics.SymbolicT && SymbolicUtils.iscall(e) || return e
    get!(results, e) do
        op, args = SymbolicUtils.operation(e), SymbolicUtils.arguments(e)
        if op === getindex && _is_call(args[1], MTKTearing.safe_ldiv)
            A, b = map(SymbolicUtils.arguments(args[1])) do M
                M = _is_call(M, SymbolicUtils.Code.with_allocator) ? SymbolicUtils.arguments(M)[2] : M
                map(m -> replace_linear_solves(m, results), Symbolics.scalarize(SymbolicUtils.unwrap_const(M)))
            end
            return _solution(A, b)[args[2]]
        end
        new_args = map(a -> replace_linear_solves(a, results), args)
        all(splat(isequal), zip(args, new_args)) ? e : SymbolicUtils.maketerm(typeof(e), op, new_args, nothing)
    end
end

# A, b such that exprs = A*variables + b, or nothing if the expressions are not affine or if excluded(a) for any element a of A
function _affine_form(exprs, variables, depends, excluded)
    A, b, isaffine = Symbolics.linear_expansion(_unwrap.(exprs), variables; get_linear_expander_of = v -> Symbolics.LinearExpander(v; strict = true))
    isaffine && !any(excluded, A) && !any(depends, b) ? (Num.(A), Num.(b)) : nothing
end

# A list of unique expressions, and variables that represent them. The names must not coincide with those of parameters
struct Definitions{T}
    expressions::Vector{T}
    variables::Vector{Num}
end
Definitions{T}() where T = Definitions{T}([], [])
function variable!(d::Definitions, e)
    i = findfirst(isequal(e), d.expressions)
    if i === nothing
        push!(d.expressions, e)
        push!(d.variables, Symbolics.variable(gensym(:v)))
        i = length(d.expressions)
    end
    d.variables[i]
end

struct Extraction
    z::Vector{Symbolics.SymbolicT}
    depends_on_z::AnySubexpression
    depends_on_signals::AnySubexpression # Inputs and time
    ζ::Definitions{Vector{Num}}       # ζ = L z, defined by the rows of L
    extracted::Dict{Any,Any}          # Results of extract!, since subexpressions may be shared
end

"""
    row, offset, nonlinear = extract!(s::Extraction, e, excluded = s.depends_on_signals, functions = nothing)

Decompose `e = row'z + offset + nonlinear`, where `offset` does not depend on `z`, and `nonlinear` depends on `z` through `s.ζ` only. Terms with coefficients for which `excluded` returns `true` are included in `nonlinear`. If `functions` are provided, the nonlinear terms are added to `functions`, and `nonlinear` is a linear combination of the corresponding variables.
"""
function extract!(s::Extraction, e, excluded = s.depends_on_signals, functions = nothing)
    e = _unwrap(e)
    get!(() -> _extract!(s, e, excluded, functions), s.extracted, (e, functions === nothing))
end
function _extract!(s, e, excluded, functions)
    row = zeros(Num, length(s.z))
    s.depends_on_z(e) || return row, Num(e), Num(0)
    if _is_solution_element(e)
        solution, i = SymbolicUtils.arguments(e)
        args = SymbolicUtils.arguments(solution)
        n = isqrt(length(args))
        A, b = args[1:n^2], args[n^2+1:end]
        if !any(s.depends_on_z, A) && !any(excluded, A) # The solution is a linear combination of the elements of b
            solve(b) = all(_is_zero, b) ? Num(0) : Num(_solution(A, b)[i])
            parts = [extract!(s, bj, excluded, functions) for bj in b]
            row = [solve([part[1][k] for part in parts]) for k in eachindex(row)]
            nonlinear = sum(_is_zero(parts[j][3]) ? Num(0) : solve([k == j for k in 1:n]) * parts[j][3] for j in 1:n)
            return row, solve([part[2] for part in parts]), nonlinear
        end
        term = Num(_solution(replace_affine!.(Ref(s), A), replace_affine!.(Ref(s), b))[i])
        return row, Num(0), functions === nothing ? term : variable!(functions, term)
    end
    SymbolicUtils.symtype(e) <: Number || unsupported("The model contains a function of an array that depends on the state: $e.")
    affine = _affine_form([e], s.z, s.depends_on_z, excluded)
    affine === nothing || return vec(affine[1]), affine[2][1], Num(0)
    op, args = SymbolicUtils.operation(e), SymbolicUtils.arguments(e)
    op === (+) && return reduce((a, b) -> a .+ b, [extract!(s, a, excluded, functions) for a in args])
    k = findall(s.depends_on_z, args)
    if length(k) == 1 && (op === (*) || op === (/) && k == [1])
        factor = op((i == k[1] ? 1 : Num(a) for (i, a) in enumerate(args))...)
        excluded(factor) || return map(a -> factor .* a, extract!(s, args[k[1]], excluded, functions))
    end
    term = Num(SymbolicUtils.maketerm(typeof(e), op, [s.depends_on_z(a) ? _unwrap(replace_affine!(s, a)) : a for a in args], nothing))
    row, Num(0), functions === nothing ? term : variable!(functions, term)
end

# Replace the affine part of the argument of a nonlinear function by a variable ζ
function replace_affine!(s::Extraction, e)
    row, offset, nonlinear = extract!(s, e)
    all(_is_zero, row) ? offset + nonlinear : offset + nonlinear + variable!(s.ζ, row)
end

_contains_operation(f, exprs) = any(AnySubexpression(e -> SymbolicUtils.iscall(e) && f(SymbolicUtils.operation(e))), exprs)

function PartiallyLinearFunction(exprs, z, u, ps, t; input_dependent = false)
    _contains_operation(op -> op isa SymbolicUtils.Operator, exprs) && unsupported("The model contains derivatives that have not been eliminated.")
    s = Extraction(z, depends_on(z), depends_on([u; t]), Definitions{Vector{Num}}(), Dict())
    functions = Definitions{Num}()
    parts = [extract!(s, e, input_dependent ? Returns(false) : s.depends_on_signals, functions) for e in exprs]
    M = Num[part[1][j] for part in parts, j in eachindex(z)]
    c = Num[part[2] for part in parts]
    generate(ex, args...) = Symbolics.build_function(ex, args..., Num.(u), ps, t; expression = Val(false), force_SA = true, cse = true)[1]
    D = nothing
    if isempty(functions.variables)
        input_matrix = _affine_form(c, u, depends_on(u), s.depends_on_signals)
        if input_matrix !== nothing && all(_is_zero, input_matrix[2])
            D = generate(input_matrix[1])
        end
        # A nonlinear part that is zero, since at least one direction is required
        variable!(s.ζ, [Num(j == 1) for j in eachindex(z)])
        variable!(functions, Num(0))
    end
    B, _ = _affine_form([part[3] for part in parts], _unwrap.(functions.variables), Returns(false), Returns(false))
    L = Num[row[j] for row in s.ζ.expressions, j in eachindex(z)]
    PartiallyLinearFunction(generate(M), generate(c), generate(B), generate(L), generate(functions.expressions, s.ζ.variables), D)
end

function _substitute_observed(iosys, exprs)
    subs = Dict{Any,Any}(_unwrap(eq.lhs) => eq.rhs for eq in ModelingToolkit.observed(iosys))
    for (k, v) in ModelingToolkit.bindings(iosys)
        v === missing || SymbolicUtils.unwrap_const(_unwrap(v)) === missing || (subs[_unwrap(k)] = v)
    end
    map(e -> _unwrap(Symbolics.fixpoint_sub(e, subs)), exprs)
end

"""
    (; dynamics, outputs) = partially_linear_model(prob::StateEstimationProblem; input_dependent_A = false)

Determine the linear and the nonlinear part of the dynamics and of the outputs from the equations of the model. An [`UnsupportedModelError`](@ref LowLevelParticleFiltersMTK.UnsupportedModelError) is thrown if the structure cannot be determined, e.g., if the model contains algebraic equations, or if the outputs depend on the disturbance inputs.

The dynamics are written on the form
```math
\\dot x = A x + c(u, p, t) + B_w w + B φ(V^T x + W^T w, u, p, t)
```
where the matrices depend on parameters only. The result is stored in `prob` and is shared by problems created by [`remake`](@ref). See [`nonlinear_dimensions`](@ref LowLevelParticleFiltersMTK.nonlinear_dimensions) for the resulting number of directions of the state space that enter nonlinearly.

If `input_dependent_A = true`, products of a state variable and a function of inputs or time are included in `A`, which is then a function of `(u, p, t)`. Otherwise, such products are included in `φ`.
"""
function partially_linear_model(prob::StateEstimationProblem; input_dependent_A = false)
    prob.p isa Union{Tuple,AbstractVector} && !ModelingToolkit.is_split(prob.iosys) || unsupported("The problem must be constructed with `split = false`, and the parameter object must be a tuple or a vector.")
    result = @lock prob.structure.lock get!(prob.structure.models, input_dependent_A) do
        try
            _partially_linear_model(prob, input_dependent_A)
        catch e
            e isa UnsupportedModelError || rethrow()
            e
        end
    end
    result isa UnsupportedModelError && throw(result)
    result
end

function _partially_linear_model(prob, input_dependent)
    (; iosys, na) = prob
    na == 0 || unsupported("The model contains $na algebraic equation(s).")
    x, u, w = map(v -> Symbolics.SymbolicT[_unwrap(vi) for vi in v], (prob.state, prob.inputs, prob.disturbance_inputs))
    t = _unwrap(ModelingToolkit.get_iv(iosys))
    equations = Dict{Any,Any}(_unwrap(only(SymbolicUtils.arguments(_unwrap(eq.lhs)))) => eq.rhs for eq in ModelingToolkit.full_equations(iosys))
    all(xi -> haskey(equations, xi), x) || unsupported("The equations of the model are not on explicit form.")
    results = Dict{Any,Any}()
    rhs = [replace_linear_solves(equations[xi], results) for xi in x]
    y = [replace_linear_solves(yi, results) for yi in _substitute_observed(iosys, prob.outputs)]
    any(depends_on(w), y) && unsupported("The outputs depend on the disturbance inputs.")
    (; dynamics = PartiallyLinearFunction(rhs, [x; w], u, prob.ps, t; input_dependent), outputs = PartiallyLinearFunction(y, x, u, prob.ps, t))
end

# The value and the partial derivatives of a matrix, which is a single matrix unless the elements are of type ForwardDiff.Dual
_value_and_partials(L::AbstractMatrix{<:Real}) = [float.(Matrix(L))]
function _value_and_partials(L::AbstractMatrix{<:ForwardDiff.Dual{<:Any,<:Any,N}}) where N
    reduce(vcat, [_value_and_partials(ForwardDiff.value.(L)), (_value_and_partials(ForwardDiff.partials.(L, i)) for i in 1:N)...])
end

# V with orthonormal columns and T such that L = T*V'. The rows of L are included one by one, in order, by the Gram-Schmidt
# method, such that V is a continuous function of L as long as the number of directions is constant. The directions of the partial
# derivatives are included, since the derivative of T would otherwise be incomplete
function _independent_directions(L)
    Ls = _value_and_partials(L)
    all(M -> all(isfinite, M), Ls) || throw(ArgumentError("The directions that enter nonlinearly are not finite for the provided parameters."))
    T = eltype(Ls[1])
    basis = Vector{T}[]
    for M in Ls, row in eachrow(M)
        scale = maximum(abs, row)
        iszero(scale) && continue
        v = row / scale
        tolerance = 100eps(T) * norm(v)
        for _ in 1:2, b in basis # The second iteration reduces the rounding errors
            v -= dot(b, v) * b
        end
        norm(v) > tolerance || continue
        v /= norm(v)
        for b in basis
            v -= dot(b, v) * b
        end
        push!(basis, v / norm(v))
    end
    n = size(L, 2)
    isempty(basis) && push!(basis, T[i == 1 for i in 1:n]) # At least one direction is required
    V = SMatrix{n,length(basis)}(reduce(hcat, basis))
    V, L * V
end

"""
    (; dynamics, outputs) = nonlinear_dimensions(prob::StateEstimationProblem; p = prob.p, input_dependent_A = false)

The number of linearly independent directions that enter nonlinearly in the continuous-time dynamics and in the outputs. The first refers to the vector `[x; w]`, of length `prob.nx + prob.nw`, and the second to `x`. The number of sigma points used by a `DirectionalMUKF` in the prediction is `2dynamics + 1`, while it is `2(prob.nx + prob.nw) + 1` for the `UnscentedKalmanFilter`. The value 1 is returned also for linear functions, since at least one direction is required.
"""
function nonlinear_dimensions(prob::StateEstimationProblem; p = prob.p, input_dependent_A = false)
    model = partially_linear_model(prob; input_dependent_A)
    u = zeros(SVector{prob.nu})
    dim(f) = size(_independent_directions(f.L(u, p, 0.0))[1], 2)
    (; dynamics = dim(model.dynamics), outputs = dim(model.outputs))
end

# Weights that represent the second and fourth moments along the axes in which the n-dimensional sigma points are placed if n is small
_default_weights(n) = n <= 3 ? MerweParams(α = 1.0, β = 0.0, κ = 3.0 - n) : TrivialParams()

_columns(M::StaticMatrix, ::Val{first}, ::Val{n}) where {first,n} = M[:, StaticArrays.SUnitRange{first,n}()]

function _measurement_model(prob, model, p)
    (; nx, nu, ny) = prob
    f = model.outputs
    u0 = zeros(SVector{nu})
    if f.D !== nothing
        D = nu == 0 ? 0 : f.D(u0, p, 0.0)
        return LinearMeasurementModel(f.M(u0, p, 0.0), D, prob.dg.Σ; ny)
    end
    V, _ = _independent_directions(f.L(u0, p, 0.0))
    # The Jacobian is only used along directions that enter linearly
    LowLevelParticleFilters.DirectionalMeasurementModel(f, prob.dg.Σ; ny, V, Cjac = (x, u, p, t) -> f.M(u, p, t), weight_params = _default_weights(size(V, 2)))
end

"""
    get_filter(prob::StateEstimationProblem, ::Type{DirectionalMUKF}; discretization = nothing, input_dependent_A = false, p = prob.p, kwargs...)

Instantiate a `DirectionalMUKF`, a variant of the unscented Kalman filter that uses sigma points only along the directions of the state space that enter the dynamics nonlinearly. The directions are determined from the equations of the model, see [`partially_linear_model`](@ref LowLevelParticleFiltersMTK.partially_linear_model). The filter can be used in the same way as the `UnscentedKalmanFilter`, and requires fewer evaluations of the dynamics if the dimension of the nonlinear part of the model is smaller than that of the state and the disturbance inputs, see [`nonlinear_dimensions`](@ref LowLevelParticleFiltersMTK.nonlinear_dimensions). An `UnsupportedModelError` is thrown for models for which the structure cannot be determined, such as models with algebraic equations.

# Discretization
- By default, the discretized dynamics `prob.f` are used, i.e., the same dynamics as for the other filters. The directions are those of the continuous-time dynamics. Unless the forward Euler method is used, the discrete-time dynamics depend nonlinearly on additional directions, with a dependence that is small for small sample intervals. The covariance along these directions is propagated using the Jacobian of the dynamics.
- `discretization`: An integrator for partially linear dynamics that preserves the number of nonlinear directions, `SeeToDee.StrangSplitting` or `SeeToDee.ExponentialEuler`. This makes the propagation consistent with the discretized dynamics, and no Jacobian is computed. In general, any function `discretization(φ, A, B, V, Ts; c, Bw, W)` that returns dynamics that can be passed to `DirectionalMUKF` without the argument `V`.
- `input_dependent_A`: Include products of state variables and functions of inputs or time in the linear part. This may reduce the number of sigma points, but the matrix exponential is computed in each time step. Only used together with `discretization`.

The matrices of the linear part, and the directions, are computed from the parameters `p` when the filter is created. To change the parameters, create a new filter, e.g., `get_filter(remake(prob; p), DirectionalMUKF; ...)`. The symbolic analysis is performed only once for each problem.

# Other options
Outputs that are linear in the state and the inputs result in a `LinearMeasurementModel`. Otherwise, a `DirectionalMeasurementModel` is used. The default `weight_params` of the unscented transform represent the second and fourth moments of a Gaussian distribution along the axes in which the sigma points are placed if the number of directions is at most three, and are otherwise equal. `kwargs` are passed to the filter constructor.
"""
function get_filter(prob::StateEstimationProblem, ::Type{DirectionalMUKF}; discretization = nothing, input_dependent_A = false, p = prob.p, kwargs...)
    input_dependent_A && discretization === nothing && throw(ArgumentError("input_dependent_A requires the argument discretization."))
    (; nx, nu, nw, Ts) = prob
    model = partially_linear_model(prob; input_dependent_A)
    f = model.dynamics
    u0 = zeros(SVector{nu})
    V, T = _independent_directions(f.L(u0, p, 0.0))
    common = (; measurement_model = _measurement_model(prob, model, p), R1 = prob.df.Σ, prob.d0, nu, Ts, p = copy_work_arrays(p),
        weight_params = _default_weights(size(V, 2)), names = SignalNames(prob.names, "DirectionalMUKF"))
    if discretization === nothing
        return DirectionalMUKF{false,true}(; dynamics = prob.f, V, common..., kwargs...)
    end
    xcols(M) = _columns(M, Val(1), Val(nx))
    wcols(M) = _columns(M, Val(nx + 1), Val(nw))
    if input_dependent_A
        A = (u, p, t) -> xcols(f.M(u, p, t))
        B = f.B
        Bw = (u, p, t) -> wcols(f.M(u, p, t))
    else
        M = f.M(u0, p, 0.0)
        A, B, Bw = xcols(M), f.B(u0, p, 0.0), wcols(M)
    end
    φ(z, u, p, t) = f.φ(T * z, u, p, t)
    Vt = V'
    dynamics = discretization(φ, A, B, xcols(Vt)', Ts; f.c, Bw, W = wcols(Vt)')
    DirectionalMUKF{false,true}(; dynamics, common..., kwargs...)
end

function propagate_distribution(f, kf::DirectionalMUKF, x, args...; kwargs...)
    hasproperty(x, :μ) || error("Expected x to be a MvNormal or SimpleMvNormal")
    params = _default_weights(length(mean(x)))
    xs = LowLevelParticleFilters.sigmapoints(mean(x), cov(x), params)
    ys = [f(x, args...; kwargs...) for x in xs]
    my = LowLevelParticleFilters.mean_with_weights(LowLevelParticleFilters.weighted_mean, ys, params)
    Sy = LowLevelParticleFilters.cov_with_weights(LowLevelParticleFilters.weighted_cov, ys, my, params)
    return SimpleMvNormal(my, Sy)
end
