# ==============================================================================
## Structure of the dynamics and the outputs
# ==============================================================================
# The dynamics are written on the form
#     ẋ = A x + c(u, p, t) + Bw w + B φ(L*[x; w], u, p, t)
# where A, B, Bw and L depend on parameters only. The rows of L are obtained from the maximal subexpressions that are affine in
# [x; w] and occur inside nonlinear functions, conditions and products. The outputs are treated in the same way.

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
struct PartiallyLinearFunction{MT,CT,BT,LT,FT}
    M::MT
    c::CT
    B::BT
    L::LT
    φ::FT
    D::Union{Nothing,Matrix{Num}} # The symbolic matrix D if c = D u, where D depends on parameters only
end

(f::PartiallyLinearFunction)(z, u, p, t) = f.M(u, p, t) * z + f.c(u, p, t) + f.B(u, p, t) * f.φ(f.L(u, p, t) * z, u, p, t)

"""
    PartiallyLinearModel

The structure of the dynamics and the outputs of a [`StateEstimationProblem`](@ref), see [`partially_linear_model`](@ref).
"""
struct PartiallyLinearModel{F,G,DT}
    dynamics::F
    outputs::G
    D::DT # Function (u, p, t) -> D if the outputs are linear, otherwise nothing
end

struct SymbolicStructure
    variables::Dict{Any,Int}  # The variables z = [x; w] and their indices
    signals::Set{Any}         # Inputs and time
    parameters::Set{Any}
    arrays::Set{Any}          # Array-valued variables with elements in any of the above
    dependence::IdDict{Any,Symbol}
    input_dependent_coefficients::Bool
end

const DEPENDENCE_ORDER = (constant = 0, parameters = 1, signals = 2, variables = 3)
_max_dependence(a, b) = DEPENDENCE_ORDER[a] >= DEPENDENCE_ORDER[b] ? a : b

# Whether an expression depends on z, on inputs or time, or on parameters only
function dependence(s::SymbolicStructure, e)
    e isa SymbolicUtils.BasicSymbolic || return :constant
    get!(s.dependence, e) do
        haskey(s.variables, e) && return :variables
        e in s.signals && return :signals
        e in s.parameters && return :parameters
        SymbolicUtils.isconst(e) && return :constant
        e in s.arrays && unsupported("The model contains a function of the complete array $e.")
        SymbolicUtils.iscall(e) || unsupported("The symbol $e is neither a state variable, an input, a parameter nor time.")
        op = SymbolicUtils.operation(e)
        op isa SymbolicUtils.Operator && unsupported("The model contains the operator $op in the expression $e.")
        d = op isa SymbolicUtils.BasicSymbolic ? dependence(s, op) : :constant
        mapreduce(a -> dependence(s, a), _max_dependence, SymbolicUtils.arguments(e); init = d)
    end
end

const ExprOrNumber = Any
struct Decomposition
    linear::Dict{Int,ExprOrNumber}                       # Coefficients of the elements of z
    offset::ExprOrNumber                                 # Independent of z
    nonlinear::Vector{Pair{ExprOrNumber,ExprOrNumber}}   # Coefficient and function that is nonlinear in z
end
Decomposition(offset) = Decomposition(Dict{Int,Any}(), offset, [])
isaffine(d::Decomposition) = isempty(d.nonlinear)

_unwrap(e) = Symbolics.unwrap(e)
_times(a, b) = _unwrap(Num(a) * Num(b))
_plus(a, b) = _unwrap(Num(a) + Num(b))

function _add!(a::Decomposition, b::Decomposition)
    for (i, c) in b.linear
        a.linear[i] = haskey(a.linear, i) ? _plus(a.linear[i], c) : c
    end
    append!(a.nonlinear, b.nonlinear)
    Decomposition(a.linear, _plus(a.offset, b.offset), a.nonlinear)
end

_affine_expression(s, d::Decomposition) = reduce(_plus, (_times(d.linear[i], v) for (v, i) in s.variables if haskey(d.linear, i)); init = d.offset)

# Multiply by a factor that is independent of z. The coefficients depend on parameters only, a factor that depends on inputs
# or time is therefore included in a nonlinear function, unless input-dependent coefficients are requested
function _scale(s, d::Decomposition, c)
    coefficient = dependence(s, c) !== :signals
    linear = Dict{Int,Any}()
    nonlinear = Pair{Any,Any}[coefficient ? _times(c, b) => ψ : b => _times(c, ψ) for (b, ψ) in d.nonlinear]
    if coefficient || s.input_dependent_coefficients
        for (i, a) in d.linear
            linear[i] = _times(c, a)
        end
    elseif !isempty(d.linear)
        push!(nonlinear, 1 => _times(c, _affine_expression(s, Decomposition(d.linear, 0, []))))
    end
    Decomposition(linear, _times(c, d.offset), nonlinear)
end

function decompose(s::SymbolicStructure, e)
    dependence(s, e) === :variables || return Decomposition(e)
    haskey(s.variables, e) && return Decomposition(Dict{Int,Any}(s.variables[e] => 1), 0, [])
    op = SymbolicUtils.operation(e)
    args = SymbolicUtils.arguments(e)
    varying(a) = dependence(s, a) === :variables
    if op === (+)
        return mapreduce(a -> decompose(s, a), _add!, args; init = Decomposition(0))
    elseif op === (-)
        length(args) == 1 && return _scale(s, decompose(s, args[1]), -1)
        return _add!(decompose(s, args[1]), _scale(s, decompose(s, args[2]), -1))
    elseif op === (*)
        k = findall(varying, args)
        c = reduce(_times, (a for a in args if !varying(a)); init = 1)
        length(k) == 1 && return _scale(s, decompose(s, args[k[1]]), c)
        ψ = reduce(_times, args[k])
        return _scale(s, Decomposition(Dict{Int,Any}(), 0, [1 => ψ]), c)
    elseif op === (/) && !varying(args[2])
        return _scale(s, decompose(s, args[1]), _unwrap(1 / Num(args[2])))
    end
    Decomposition(Dict{Int,Any}(), 0, [1 => e])
end

# Replace the affine subexpressions of a nonlinear function by elements of the vector L*z
struct AffineForms
    rows::Vector{Dict{Int,Any}}
    symbols::Vector{Any}
end
function _symbol!(f::AffineForms, row)
    i = findfirst(r -> keys(r) == keys(row) && all(k -> isequal(r[k], row[k]), keys(r)), f.rows)
    if i === nothing
        push!(f.rows, row)
        push!(f.symbols, _unwrap(only(@variables $(gensym(:ζ))))) # Must not coincide with the name of a parameter
        i = length(f.rows)
    end
    f.symbols[i]
end

function replace_affine!(f::AffineForms, s::SymbolicStructure, e)
    dependence(s, e) === :variables || return e
    d = decompose(s, e)
    if length(d.nonlinear) == 1 && isequal(d.nonlinear[1].second, e) # The expression is not a sum and has no constant factor
        op = SymbolicUtils.operation(e)
        op isa SymbolicUtils.BasicSymbolic && dependence(s, op) === :variables && unsupported("The function $op depends on the state.")
        args = map(a -> replace_affine!(f, s, a), SymbolicUtils.arguments(e))
        return SymbolicUtils.maketerm(typeof(e), op, args, nothing)
    end
    r = d.offset
    isempty(d.linear) || (r = _plus(r, _symbol!(f, d.linear)))
    for (b, ψ) in d.nonlinear
        r = _plus(r, _times(b, replace_affine!(f, s, ψ)))
    end
    r
end

_generate(ex, args...) = Symbolics.build_function(ex, args...; expression = Val(false), force_SA = true, cse = true)[1]

function PartiallyLinearFunction(s::SymbolicStructure, exprs, nz, u, ps, t)
    ds = map(e -> decompose(s, e), exprs)
    # Input-dependent coefficients are used only outside of nonlinear functions
    s = SymbolicStructure(s.variables, s.signals, s.parameters, s.arrays, s.dependence, false)
    n = length(exprs)
    functions = Any[]
    coefficients = Dict{Tuple{Int,Int},Any}()
    for (i, d) in enumerate(ds), (b, ψ) in d.nonlinear
        j = findfirst(isequal(ψ), functions)
        if j === nothing
            push!(functions, ψ)
            j = length(functions)
        end
        coefficients[i, j] = haskey(coefficients, (i, j)) ? _plus(coefficients[i, j], b) : b
    end
    forms = AffineForms([], [])
    φ = Num[replace_affine!(forms, s, ψ) for ψ in functions]
    if isempty(φ) # A linear function is represented by a nonlinear part that is zero, since at least one direction is required
        push!(φ, 0)
        _symbol!(forms, Dict{Int,Any}(1 => 1))
    end
    M = Num[get(d.linear, i, 0) for d in ds, i in 1:nz]
    L = Num[get(r, i, 0) for r in forms.rows, i in 1:nz]
    B = Num[get(coefficients, (i, j), 0) for i in 1:n, j in eachindex(φ)]
    c = Num[d.offset for d in ds]
    D = isempty(functions) ? _input_matrix(s, c, u) : nothing
    gen(M) = _generate(M, u, ps, t)
    PartiallyLinearFunction(gen(M), gen(c), gen(B), gen(L), _generate(φ, Num.(forms.symbols), u, ps, t), D)
end

_occurs(v, e) = isequal(v, e) || SymbolicUtils.iscall(e) && any(a -> _occurs(v, a), SymbolicUtils.arguments(e))

_is_zero(e) = (v = SymbolicUtils.unwrap_const(_unwrap(e)); v isa Number && iszero(v))

# D such that c = D*u, where D depends on parameters only, or nothing
function _input_matrix(s, c, u)
    si = SymbolicStructure(Dict{Any,Int}(_unwrap(ui) => i for (i, ui) in enumerate(u)), setdiff(s.signals, _unwrap.(u)), s.parameters, s.arrays, IdDict(), false)
    ds = map(e -> decompose(si, _unwrap(e)), c)
    all(d -> isaffine(d) && _is_zero(d.offset), ds) || return nothing
    Num[get(d.linear, j, 0) for d in ds, j in eachindex(u)]
end

function _substitute_observed(iosys, exprs)
    subs = Dict{Any,Any}(_unwrap(eq.lhs) => eq.rhs for eq in ModelingToolkit.observed(iosys))
    for (k, v) in ModelingToolkit.bindings(iosys)
        v === missing || SymbolicUtils.unwrap_const(_unwrap(v)) === missing || (subs[_unwrap(k)] = v)
    end
    map(e -> _unwrap(Symbolics.fixpoint_sub(e, subs)), exprs)
end

"""
    model = partially_linear_model(prob::StateEstimationProblem; input_dependent_A = false)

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

function _partially_linear_model(prob, input_dependent_A)
    (; iosys, nx, nw, na) = prob
    na == 0 || unsupported("The model contains $na algebraic equation(s).")
    t = ModelingToolkit.get_iv(iosys)
    x, u, w, ps = map(v -> Any[_unwrap(vi) for vi in v], (prob.state, prob.inputs, prob.disturbance_inputs, prob.ps))
    variables = Dict{Any,Int}(z => i for (i, z) in enumerate([x; w]))
    parameters = Set{Any}(ps)
    # The elements of array-valued parameters that are part of the parameter object
    for q in ps
        _isarraysym(q) && union!(parameters, _unwrap.(vec(collect(Symbolics.wrap(q)))))
    end
    arrays = Set{Any}(SymbolicUtils.arguments(v)[1] for v in [x; w; u] if _is_array_element(v))
    s = SymbolicStructure(variables, Set{Any}([u; _unwrap(t)]), parameters, arrays, IdDict(), input_dependent_A)

    equations = Dict{Any,Any}(_unwrap(only(SymbolicUtils.arguments(_unwrap(eq.lhs)))) => eq.rhs for eq in ModelingToolkit.full_equations(iosys))
    all(xi -> haskey(equations, xi), x) || unsupported("The equations of the model are not on explicit form.")
    rhs = _substitute_observed(iosys, [equations[xi] for xi in x])
    dynamics = PartiallyLinearFunction(s, rhs, nx + nw, prob.inputs, prob.ps, t)

    y = _substitute_observed(iosys, prob.outputs)
    any(e -> any(wi -> _occurs(wi, e), w), y) && unsupported("The outputs depend on the disturbance inputs.")
    sy = SymbolicStructure(filter(((_, i),) -> i <= nx, variables), s.signals, parameters, arrays, IdDict(), false)
    outputs = PartiallyLinearFunction(sy, y, nx, prob.inputs, prob.ps, t)
    D = outputs.D === nothing ? nothing : _generate(outputs.D, prob.inputs, prob.ps, t)
    PartiallyLinearModel(dynamics, outputs, D)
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
    if model.D !== nothing
        D = nu == 0 ? 0 : model.D(u0, p, 0.0)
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
    common = (; measurement_model = _measurement_model(prob, model, p), R1 = prob.df.Σ, prob.d0, nu, Ts, p,
        weight_params = _default_weights(size(V, 2)), names = SignalNames(prob.names, "DirectionalMUKF"))
    if discretization === nothing
        return DirectionalMUKF{false,true}(; dynamics = prob.f, V, common..., kwargs...)
    end
    xcols(M) = _columns(M, Val(1), Val(nx))
    wcols(M) = _columns(M, Val(nx + 1), Val(nw))
    if input_dependent_A
        A = (u, p, t) -> xcols(f.M(u, p, t))
        Bw = (u, p, t) -> wcols(f.M(u, p, t))
    else
        M = f.M(u0, p, 0.0)
        A, Bw = xcols(M), wcols(M)
    end
    φ(z, u, p, t) = f.φ(T * z, u, p, t)
    Vt = V'
    dynamics = discretization(φ, A, f.B(u0, p, 0.0), xcols(Vt)', Ts; f.c, Bw, W = wcols(Vt)')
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
