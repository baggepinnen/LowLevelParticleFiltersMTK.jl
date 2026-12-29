# ==============================================================================
## Models with algebraic equations
# ==============================================================================
# The state descriptor of a model with algebraic equations consists of the differential state variables x and the algebraic variables
# z. The filter state is x, and z is a function of [x; w], u, p and t that is defined by the algebraic equations and computed
# numerically. The equations are divided into blocks that are solved one after the other. With v = [x; w], the residual of a block is
#     r(v, z) = M [v; z] + c(u, p, t) + B φ(L [v; z], u, p, t)
# and z thus depends on v through the products of v and the corresponding columns of M and L only. These rows are included in L of
# the functions in which z occurs, such that these functions are of the same form as those of a model without algebraic equations

# Equations that are solved together for the algebraic variables with indices inds
struct AlgebraicBlock{F,I<:SVector,S}
    residual::F # PartiallyLinearFunction of [v; z]
    inds::I
    variables::S
    required::Vector{Int} # The indices of all algebraic variables on which the solution depends, including inds
end

# All algebraic equations, with the state of the solver. The latest solution is used as the initial guess
struct AlgebraicEquations{B<:Tuple,NV,D,I,S,G}
    blocks::B
    nv::NV         # Val(length(v))
    descriptor::D  # [x; z][descriptor] is ordered as the state variables of the problem
    x_inds::I
    solver::S      # nothing for the internal Newton method
    initial_guess::G
    latest::Base.RefValue{G}
end

function AlgebraicEquations(eqs::AlgebraicEquations; solver = eqs.solver, guess = eqs.initial_guess)
    AlgebraicEquations(eqs.blocks, eqs.nv, eqs.descriptor, eqs.x_inds, solver, guess, Ref(guess))
end

_rows(ζ::StaticVector, ::Val{first}, ::Val{n}) where {first,n} = ζ[StaticArrays.SUnitRange{first,n}()]
_rows(ζ, ::Val{first}, ::Val{n}) where {first,n} = ζ[first:first+n-1]

# The columns of v and z of a matrix with nv + nz columns
_v_columns(M, ::Val{nv}) where nv = _columns(M, Val(1), Val(nv))
_z_columns(M, ::Val{nv}, ::Val{nz}) where {nv,nz} = _columns(M, Val(nv + 1), Val(nz))

## Solution of the algebraic equations
# The number of nested levels of dual numbers
_nesting(::Type) = 0
_nesting(::Type{<:ForwardDiff.Dual{<:Any,V}}) where V = 1 + _nesting(V)
_strip_dual(x) = x
_strip_dual(x::ForwardDiff.Dual) = _strip_dual(ForwardDiff.value(x))
_strip_dual(x::AbstractArray{<:ForwardDiff.Dual}) = map(_strip_dual, x)
_strip_dual(x::AbstractArray{T}) where T<:Real = isconcretetype(T) ? x : map(_strip_dual, x) # May contain dual numbers
# The parameters may be a long tuple, for which the result type of map is not inferred
@generated function _strip_dual(x::T) where T<:Tuple
    may_contain_dual(P) = P <: AbstractArray ? _nesting(eltype(P)) > 0 || eltype(P) <: Real && !isconcretetype(eltype(P)) : _nesting(P) > 0
    any(may_contain_dual, fieldtypes(T)) || return :x
    :(tuple($((:(_strip_dual(x[$i])) for i in 1:fieldcount(T))...)))
end
function _strip_dual(p::ModelingToolkit.MTKParameters)
    _nesting(_numeric_eltype(p)) == 0 && return p
    ModelingToolkit.MTKParameters(map(_strip_dual, (p.tunable, p.initials, p.discrete, p.constant))..., p.nonnumeric, p.caches)
end

# The residual as a function of the unknowns of the block, and the magnitude of its terms, which determines the rounding errors
struct BlockResidual{Z,I,ZE,VE,MT,BT,LT,F,U,P,T}
    z::Z   # All algebraic variables, of which those in inds are replaced
    inds::I
    r0::ZE # The terms that do not depend on z
    ζ0::VE
    M::MT
    B::BT
    L::LT
    φ::F
    u::U
    p::P
    t::T
end
_insert(z::SVector{n}, y, inds) where n = SVector{n}(ntuple(i -> (j = findfirst(==(i), inds); j === nothing ? z[i] + zero(eltype(y)) : y[j] + zero(eltype(z))), Val(n)))
function _terms(r::BlockResidual, y)
    z = _insert(r.z, y, r.inds)
    z, r.φ(r.ζ0 + r.L * z, r.u, r.p, r.t)
end
function (r::BlockResidual{<:Any,<:SVector{n}})(y) where n
    z, φ = _terms(r, y)
    SVector{n}(r.r0 + r.M * z + r.B * φ)
end
function _magnitude(r::BlockResidual{<:Any,<:SVector{n}}, y) where n
    z, φ = _terms(r, y)
    SVector{n}(abs.(r.r0) + abs.(r.M) * abs.(z) + abs.(r.B) * abs.(φ))
end

_finite(x) = all(isfinite, x)
# Solution of J*Δ = -r, not finite if J is singular
function _newton_step(J::SMatrix{n,n}, r) where n
    F = lu(J; check = false)
    issuccess(F) && _finite(J) ? -(F \ r) : fill(eltype(r)(NaN), SVector{n})
end

# Functions may be undefined for the points that are evaluated during the search for a solution
_evaluate(f::F, y) where F = try
    f(y)
catch e
    e isa DomainError || rethrow()
    oftype(y, y .* eltype(y)(NaN))
end

"""
    y, converged = _newton(f::BlockResidual, y0)

Damped Newton iterations. A step is accepted if it reduces the size of the Newton correction computed with the same Jacobian, which makes the iterations independent of the scaling of the equations.
"""
function _newton(f::F, y0; maxiters = 100) where F
    T = eltype(y0)
    y, r = y0, _evaluate(f, y0)
    for _ in 1:maxiters
        _finite(r) || return y, false
        all(iszero, r) && return y, true
        J = ForwardDiff.jacobian(f, y)
        Δ = _newton_step(J, r)
        _finite(Δ) || return y, _is_rounding_error(f, y, r)
        if all(abs.(Δ) .<= 100eps(T) .* abs.(y)) || _is_rounding_error(f, y, r)
            y⁺ = y + Δ
            r⁺ = _evaluate(f, y⁺)
            return all(abs.(r⁺) .<= abs.(r)) ? y⁺ : y, true
        end
        weights = max.(abs.(y), abs.(Δ), floatmin(T))
        size, α = maximum(abs.(Δ) ./ weights), one(T)
        while true
            y⁺ = y + α * Δ
            r⁺ = _evaluate(f, y⁺)
            if _finite(r⁺) && maximum(abs.(_newton_step(J, r⁺)) ./ weights) <= (1 - α / 4) * size
                y, r = y⁺, r⁺
                break
            end
            α /= 2
            # Without progress, the current point is a solution if the remaining correction is caused by rounding errors. These are not
            # proportional to y if y is close to zero
            α < eps(T)^(1//3) && return y, all(abs.(Δ) .<= max.(eps(T)^(2//3) .* abs.(y), 10eps(T))) && _changes_sign(f, y, r, 100Δ)
        end
    end
    y, _finite(r) && _is_rounding_error(f, y, r)
end
# In contrast to a local minimum of the residual, all residuals change sign and increase in magnitude if y is a solution
function _changes_sign(f, y, r, δ)
    r⁻, r⁺ = _evaluate(f, y - δ), _evaluate(f, y + δ)
    all(iszero.(r) .| (r⁻ .* r⁺ .< 0) .& (min.(abs.(r⁻), abs.(r⁺)) .> 10 .* abs.(r)))
end
_is_rounding_error(f, y, r) = all(abs.(r) .<= 10eps(eltype(r)) .* _magnitude(f, y))

_solve(::Nothing, f, y0::SVector) = _newton(f, y0)
function _solve(::Nothing, f, y0::SVector{1})
    y, converged = _newton(f, y0)
    converged ? (y, true) : _bracket(f, y0)
end

"""
    y, converged = _bracket(f::BlockResidual, y0)

Solution of a scalar equation, used if the Newton iterations fail. An interval in which the residual changes sign is searched for in the neighborhood of `y0`, and is reduced by bisection. A change of sign at a discontinuity is not accepted as a solution.
"""
function _bracket(f::F, y0::SVector{1,T}) where {F,T}
    g(y) = _evaluate(f, SVector(y))[1]
    a = b = y0[1]
    ga = gb = g(a)
    δ = max(cbrt(eps(T)) * abs(a), eps(T)) # The scale of the solution is unknown if the initial guess is close to zero
    while signbit(ga) == signbit(gb) || !isfinite(ga)
        a⁻, b⁺ = a - δ, b + δ
        isfinite(a⁻) && isfinite(b⁺) || return y0, false
        g⁻, g⁺ = g(a⁻), g(b⁺)
        # Select one of the intervals at the ends if it contains the change of sign
        if isfinite(ga) && isfinite(g⁻) && signbit(g⁻) != signbit(ga)
            a, b, ga, gb = a⁻, a, g⁻, ga
        elseif isfinite(gb) && isfinite(g⁺) && signbit(g⁺) != signbit(gb)
            a, b, ga, gb = b, b⁺, gb, g⁺
        else
            isfinite(g⁻) && ((a, ga) = (a⁻, g⁻))
            isfinite(g⁺) && ((b, gb) = (b⁺, g⁺))
            δ *= 2
        end
    end
    width = b - a
    while true
        c = a + (b - a) / 2
        a < c < b || break
        gc = g(c)
        isfinite(gc) || return y0, false
        signbit(gc) == signbit(ga) ? ((a, ga) = (c, gc)) : ((b, gb) = (c, gc))
    end
    y, r = abs(ga) < abs(gb) ? (a, ga) : (b, gb)
    # For a continuous function, the residual is much larger at some distance from the solution. This is not the case at a discontinuity
    distance = sqrt(eps(T)) * max(abs(y), width)
    large(r⁺) = !isfinite(r⁺) || abs(r⁺) > 100abs(r)
    SVector(y), iszero(r) || large(g(y - distance)) && large(g(y + distance)) || _is_rounding_error(f, SVector(y), SVector(r))
end

# The result of a solver provided by the user is refined and verified by the Newton method
function _solve(solver, f, y0::SVector{n,T}) where {n,T}
    y = SVector{n,T}(solver(f, y0))
    _finite(y) ? _newton(f, y) : (y, false)
end

@noinline function _throw_not_solved(variables, y0, x)
    throw(ErrorException("The algebraic equations could not be solved for the variables ($(join(variables, ", "))), with the initial guess $(Vector(y0)). The nonlinear part of the equations was evaluated for the linear combinations of the state $(Vector(x)). Possible causes are that no solution exists for a state in which the model is evaluated, e.g., due to a large covariance of the state, or that the initial guess is not sufficiently accurate. The initial guess is given by the initial values of the algebraic variables in the problem. A solver can be provided using the keyword argument `constraint_solver` of `get_filter`."))
end
@noinline function _throw_singular(variables)
    throw(ErrorException("The derivatives of the algebraic variables ($(join(variables, ", "))) are not defined, since the Jacobian of the algebraic equations with respect to these variables is singular at the solution."))
end
@noinline function _throw_dual(variables)
    throw(ArgumentError("The algebraic equations for the variables ($(join(variables, ", "))) contain dual numbers that are stored in a parameter that is not a number or an array of numbers, e.g., in a struct. Derivatives with respect to such parameters are not supported for models with algebraic equations."))
end

# z where the variables of the block are replaced by the solution. ζ consists of the products of v and the columns of M and L
function _solve_block(eqs::AlgebraicEquations, b::AlgebraicBlock, ζM, ζL, z::SVector{nz}, u, p, t) where nz
    f = b.residual
    nzv = Val(nz)
    function residual(z, ζM, ζL, u, p, t)
        BlockResidual(z, b.inds, ζM + f.c(u, p, t), ζL, _z_columns(f.M(u, p, t), eqs.nv, nzv), f.B(u, p, t), _z_columns(f.L(u, p, t), eqs.nv, nzv), f.φ, u, p, t)
    end
    values = residual(_strip_dual(z), _strip_dual(ζM), _strip_dual(ζL), _strip_dual(u), _strip_dual(p), _strip_dual(t)) # map over a tuple would prevent inference, since the function is called by map
    guess = eqs.latest[][b.inds]
    # The type of the residual is normally inferred, in which case the function is not called
    Base.promote_op(values, typeof(guess)) <: SVector{<:Any,<:AbstractFloat} || !(eltype(_evaluate(values, guess)) <: ForwardDiff.Dual) || _throw_dual(b.variables)
    y, converged = _solve(eqs.solver, values, guess)
    if !converged
        guess = eqs.initial_guess[b.inds]
        y, converged = _solve(eqs.solver, values, guess)
        converged || _throw_not_solved(b.variables, guess, ζL)
    end
    eqs.latest[] = _insert(eqs.latest[], y, b.inds)
    y = _differentiate(residual(z, ζM, ζL, u, p, t), y, b.variables)
    _insert(z, y, b.inds)
end

# The solution y of f(y) = 0 is known for the values of dual numbers in f. A Newton iteration with dual numbers yields the partial
# derivatives, according to the implicit function theorem. Each iteration doubles the order of the derivatives that are correct
function _differentiate(f::F, y, variables) where F
    r = f(y)
    _differentiate(f, y, r, Val(_nesting(eltype(r))), Val(0), variables)
end
_differentiate(f, y, r, ::Val{0}, ::Val{0}, variables) = y
function _differentiate(f::F, y, r, order::Val{n}, ::Val{correct}, variables) where {F,n,correct}
    J = ForwardDiff.jacobian(f, y)
    Δ = _newton_step(n == 1 ? map(_strip_dual, J) : J, r)
    _finite(Δ) || _throw_singular(variables)
    y⁺ = y + Δ
    2correct + 1 >= n ? y⁺ : _differentiate(f, y⁺, f(y⁺), order, Val(2correct + 1), variables)
end

# The solution for all blocks. ζs contains the products of v and the rows of M and L for each block
_solve_blocks(eqs, ::Tuple{}, ::Tuple, z, u, p, t) = z
function _solve_blocks(eqs, blocks::Tuple, ζs::Tuple, z, u, p, t)
    z = _solve_block(eqs, blocks[1], ζs[1]..., z, u, p, t)
    _solve_blocks(eqs, Base.tail(blocks), Base.tail(ζs), z, u, p, t)
end

"The algebraic variables for `v = [x; w]`. Variables that are not determined by the blocks of `eqs` are equal to the initial guess."
function algebraic_variables(eqs::AlgebraicEquations, v, u, p, t)
    ζs = map(b -> (_v_columns(b.residual.M(u, p, t), eqs.nv) * v, _v_columns(b.residual.L(u, p, t), eqs.nv) * v), eqs.blocks)
    _solve_blocks(eqs, eqs.blocks, ζs, eqs.initial_guess, u, p, t)
end

"The complete state descriptor, ordered as `prob.state`, for the differential state variables `x`"
function state_descriptor(eqs::AlgebraicEquations, x, w, u, p, t)
    z = algebraic_variables(eqs, [x; w], u, p, t)
    [x; z][eqs.descriptor]
end

## Functions of the differential state variables
# The nonlinear part of a function f in which the algebraic variables occur. The argument contains L*v of f, followed by those of the
# blocks, and the value is [f.φ; z]
struct ReducedNonlinearity{F,E,NV,N,NB}
    f::F
    eqs::E
    nv::NV # Val(length(v)) of f
    n::N   # Val(size(L, 1)) of f
    nb::NB # The number of rows of M and L for each block
end
function (φ::ReducedNonlinearity)(ζ, u, p, t)
    (; f, eqs) = φ
    z = _solve_blocks(eqs, eqs.blocks, _split(ζ, φ.n, φ.nb...), eqs.initial_guess, u, p, t)
    ζf = _rows(ζ, Val(1), φ.n) + _z_columns(f.L(u, p, t), φ.nv, _length(z)) * z
    [f.φ(ζf, u, p, t); z]
end
_length(::SVector{n}) where n = Val(n)
_split(ζ, ::Val) = ()
_split(ζ, ::Val{i}, (M, L)::Tuple{Val{nM},Val{nL}}, nb...) where {i,nM,nL} = ((_rows(ζ, Val(i + 1), M), _rows(ζ, Val(i + nM + 1), L)), _split(ζ, Val(i + nM + nL), nb...)...)

# A function f of [v; z], for which z is the solution of the algebraic equations, as a function of v. In the outputs, v = x and w = 0
function reduce_function(f::PartiallyLinearFunction, eqs::AlgebraicEquations, nv, u, p, t)
    nz = _length(eqs.initial_guess)
    M(u, p, t) = _v_columns(f.M(u, p, t), nv)
    B(u, p, t) = [f.B(u, p, t) _z_columns(f.M(u, p, t), nv, nz)]
    L(u, p, t) = reduce(vcat, (_v_columns(f.L(u, p, t), nv), map(b -> [_v_columns(b.residual.M(u, p, t), nv); _v_columns(b.residual.L(u, p, t), nv)], eqs.blocks)...))
    nb = map(b -> (Val(size(b.residual.M(u, p, t), 1)), Val(size(b.residual.L(u, p, t), 1))), eqs.blocks)
    PartiallyLinearFunction(M, f.c, B, L, ReducedNonlinearity(f, eqs, nv, Val(size(f.L(u, p, t), 1)), nb), nothing)
end

# Replace the solver and the initial guess of a function returned by partially_linear_model. The blocks may be a subset of those of eqs
_replace_solver(f::PartiallyLinearFunction, eqs) = f
function _replace_solver(f::PartiallyLinearFunction{<:Any,<:Any,<:Any,<:Any,<:ReducedNonlinearity}, eqs)
    φ = f.φ
    φ = ReducedNonlinearity(φ.f, AlgebraicEquations(φ.eqs.blocks, eqs.nv, eqs.descriptor, eqs.x_inds, eqs.solver, eqs.initial_guess, eqs.latest), φ.nv, φ.n, φ.nb)
    PartiallyLinearFunction(f.M, f.c, f.B, f.L, φ, f.D)
end

"The continuous-time dynamics `f([x; w], u, p, t)` of the differential state variables as a function `(x, u, p, t, w)`"
struct ReducedDynamics{F,W}
    f::F
    w0::W
end
(d::ReducedDynamics)(x, u, p, t, w = d.w0) = d.f([x; w], u, p, t)

"The same dynamics, computed by the function `f(xz, u, p, t, w)` of the complete state descriptor. This function evaluates also the algebraic equations, and is only used if all of these are solved."
struct DescriptorDynamics{F,E,W}
    f::F
    eqs::E
    w0::W
end
(d::DescriptorDynamics)(x, u, p, t, w = d.w0) = d.f(state_descriptor(d.eqs, x, w, u, p, t), u, p, t, w)[d.eqs.x_inds]

"A function `g(xz, u, p, t)` of the complete state descriptor as a function of the differential state variables"
struct ReducedOutput{G,E,W}
    g::G
    eqs::E
    w0::W
end
(g::ReducedOutput)(x, u, p, t) = g.g(state_descriptor(g.eqs, x, g.w0, u, p, t), u, p, t)

function _reduce_output(g, eqs, prob, sym, from_start)
    guess = from_start ? eqs.initial_guess : eqs.latest[]
    exprs = _substitute_observed(prob.iosys, sym)
    used = findall(zi -> any(Occurrence(zi), exprs), prob.state[prob.a_inds])
    required = reduce(vcat, (b.required for b in eqs.blocks if !isdisjoint(b.inds, used)); init = Int[])
    blocks = filter(b -> !isdisjoint(b.inds, required), eqs.blocks)
    ReducedOutput(g, AlgebraicEquations(blocks, eqs.nv, eqs.descriptor, eqs.x_inds, eqs.solver, eqs.initial_guess, Ref(guess)), zeros(SVector{prob.nw}))
end

# The discrete-time dynamics of a filter for a model with algebraic equations, which contain the equations for use in symbolic indexing
struct ConstrainedDynamics{D,E}
    dynamics::D
    eqs::E
end
(d::ConstrainedDynamics)(args...) = d.dynamics(args...)
LowLevelParticleFilters.integrator_Ts(d::ConstrainedDynamics) = LowLevelParticleFilters.integrator_Ts(d.dynamics)
LowLevelParticleFilters.check_integrator(d::ConstrainedDynamics, args...) = LowLevelParticleFilters.check_integrator(d.dynamics, args...)
LowLevelParticleFilters.evaluate_integrator(d::ConstrainedDynamics, args...) = LowLevelParticleFilters.evaluate_integrator(d.dynamics, args...)

"The algebraic equations of a filter for which the state consists of the differential state variables, otherwise `nothing`"
algebraic_equations(kf) = nothing
algebraic_equations(kf::DirectionalMUKF) = _algebraic_equations(kf.dynamics)
_algebraic_equations(dynamics) = nothing
_algebraic_equations(d::ConstrainedDynamics) = d.eqs

# The state variables, initial distribution and signal names of the filter
_filter_states(prob, ::Nothing) = prob.state
_filter_states(prob, eqs::AlgebraicEquations) = prob.state[eqs.x_inds]
_filter_d0(prob, ::Nothing) = prob.d0
_filter_d0(prob, eqs::AlgebraicEquations) = SimpleMvNormal(prob.d0.μ[eqs.x_inds], prob.d0.Σ[eqs.x_inds, eqs.x_inds])
_filter_names(prob, ::Nothing) = prob.names
_filter_names(prob, eqs::AlgebraicEquations) = SignalNames(; x = prob.names.x[eqs.x_inds], prob.names.u, prob.names.y, prob.names.name)

_constrain(dynamics, ::Nothing) = dynamics
_constrain(dynamics, eqs::AlgebraicEquations) = ConstrainedDynamics(dynamics, eqs)
_filter_dynamics(prob, _, ::Nothing) = prob.f
function _filter_dynamics(prob, dynamics, eqs::AlgebraicEquations)
    w0 = zeros(SVector{prob.nw})
    all_solved = dynamics.φ isa ReducedNonlinearity && length(dynamics.φ.eqs.blocks) == length(eqs.blocks)
    f = all_solved ? DescriptorDynamics(prob.f_cont, eqs, w0) : ReducedDynamics(dynamics, w0)
    ConstrainedDynamics(prob.discretize(f, collect(eachindex(prob.x_inds)), Int[], prob.x_inds), eqs)
end

# The mean of the initial distribution
_initial_guess(prob) = SVector{prob.na}(float.(_strip_dual(mean(prob.d0))[prob.a_inds]))

# The model and the algebraic equations of a filter. The state of the solver is not shared by different filters
function _select_solver(prob, model, solver)
    if prob.na == 0
        solver === nothing || throw(ArgumentError("The argument constraint_solver was provided, but the model has no algebraic equations."))
        return model, nothing
    end
    guess = _initial_guess(prob)
    eqs = AlgebraicEquations(model.algebraic; solver, guess)
    (; dynamics = _replace_solver(model.dynamics, eqs), outputs = _replace_solver(model.outputs, eqs), algebraic = eqs), eqs
end

## Structure of the equations
# Blocks of equations that must be solved together, as pairs (equations, variables), in an order for which each block depends on the
# variables of itself and of the preceding blocks. incidence[i, j] is true if variable j occurs in equation i
function _blocks(incidence)
    n = size(incidence, 1)
    equation = zeros(Int, n) # The equation that is assigned to each variable
    function assign!(i, visited)
        for j in 1:n
            incidence[i, j] && !visited[j] || continue
            visited[j] = true
            if equation[j] == 0 || assign!(equation[j], visited)
                equation[j] = i
                return true
            end
        end
        false
    end
    all(i -> assign!(i, falses(n)), 1:n) || unsupported("The algebraic equations are structurally singular.")
    depends = incidence[equation, :] .| (I(n) .> 0) # depends[i, j] if the equation for variable i contains variable j
    for k in 1:n, i in 1:n, j in 1:n # Transitive closure
        depends[i, j] |= depends[i, k] && depends[k, j]
    end
    components = unique(findall(j -> depends[i, j] && depends[j, i], 1:n) for i in 1:n)
    sort!(components; by = c -> count(depends[c[1], :]))
    [(equation[c], c) for c in components], depends
end

# A function that determines if an expression contains the variable v. Other elements of the same array are different variables
struct Occurrence
    variable::Any
    array::Any
    results::Dict{Any,Bool}
end
function Occurrence(v)
    v = unwrap(v)
    Occurrence(v, _is_array_element(v) ? SymbolicUtils.arguments(v)[1] : v, Dict())
end
function (o::Occurrence)(e)
    e = SymbolicUtils.unwrap_const(unwrap(e))
    e isa AbstractArray && return any(o, e)
    e isa Symbolics.SymbolicT || return false
    get!(o.results, e) do
        (isequal(e, o.variable) || isequal(e, o.array)) && return true
        SymbolicUtils.iscall(e) && !_is_initial(e) || return false
        args = SymbolicUtils.arguments(e)
        _is_array_element(e) && all(i -> SymbolicUtils.unwrap_const(unwrap(i)) isa Integer, args[2:end]) && isequal(args[1], o.array) && return false
        any(o, args)
    end
end

function _reduced_model(prob, input_dependent, static)
    (; iosys, nx, x_inds, a_inds) = prob
    length(x_inds) + length(a_inds) == nx && !isempty(x_inds) || unsupported("The model has no differential state variables.")
    sym(v) = Symbolics.SymbolicT[unwrap(vi) for vi in v]
    x, z, u, w = sym(prob.state[x_inds]), sym(prob.state[a_inds]), sym(prob.inputs), sym(prob.disturbance_inputs)
    t = unwrap(ModelingToolkit.get_iv(iosys))
    results = Dict{Any,Any}()
    equations = ModelingToolkit.full_equations(iosys)
    isalg = ModelingToolkit.is_alg_equation.(equations)
    differential = Dict{Any,Any}(unwrap(only(SymbolicUtils.arguments(unwrap(eq.lhs)))) => eq.rhs for eq in equations[.!isalg])
    all(xi -> haskey(differential, xi), x) && count(isalg) == length(z) || unsupported("The equations of the model are not on explicit form.")
    rhs = [replace_linear_solves(differential[xi], results) for xi in x]
    residuals = [replace_linear_solves(eq.rhs - eq.lhs, results) for eq in equations[isalg]]
    y = check_outputs(prob)

    contains = [Occurrence(zi) for zi in z]
    blocks, depends = _blocks([c(r) for r in residuals, c in contains])
    linear(exprs, v; kwargs...) = PartiallyLinearFunction(exprs, v, u, prob.ps, t; iosys, static, kwargs...)
    algebraic = map(((e, c),) -> AlgebraicBlock(linear(residuals[e], [x; w; z]), SVector{length(c)}(c), string.(z[c]), findall(depends[c[1], :])), blocks)
    guess = _initial_guess(prob) # Replaced by _select_solver
    indices(v) = static ? SVector{length(v)}(v) : v
    equations_for(blocks) = AlgebraicEquations(Tuple(blocks), Val(length(x) + length(w)), indices(invperm([x_inds; a_inds])), indices(x_inds), nothing, guess, Ref(guess))
    function required_blocks(exprs)
        required = findall(c -> any(c, exprs), contains)
        filter(i -> any(j -> depends[j, blocks[i][2][1]], required), eachindex(blocks))
    end
    check_noise(prob, vcat(Symbolics.SymbolicT[], (unwrap.(residuals[blocks[i][1]]) for i in required_blocks(y))...))
    function reduced(exprs, v; kwargs...)
        selected = required_blocks(exprs)
        isempty(selected) && return linear(exprs, v; kwargs...)
        reduce_function(linear(exprs, [v; z]; kwargs...), equations_for(algebraic[selected]), Val(length(v)), zeros(SVector{length(u)}), prob.p, 0.0)
    end
    (; dynamics = reduced(rhs, [x; w]; input_dependent), outputs = reduced(y, x), algebraic = equations_for(algebraic))
end
