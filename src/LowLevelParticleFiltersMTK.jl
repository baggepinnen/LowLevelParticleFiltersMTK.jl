module LowLevelParticleFiltersMTK


using ModelingToolkit, Symbolics
using Symbolics: unwrap
using LowLevelParticleFilters
using LowLevelParticleFilters: SimpleMvNormal, AbstractKalmanFilter, DAEUnscentedKalmanFilter, DirectionalMUKF, TrivialParams, MerweParams, SignalNames
using MonteCarloMeasurements
using MonteCarloMeasurements: bymap
using Distributions
using ForwardDiff
using LinearAlgebra, Statistics
using StaticArrays
using RecipesBase
using ModelingToolkit: generate_control_function, build_explicit_observed_function, SymbolicUtils, ModelingToolkitBase, MTKTearing
using ModelingToolkit.ModelingToolkitBase.RuntimeGeneratedFunctions: RuntimeGeneratedFunction, get_expression
using ModelingToolkit.StructuralTransformations: DefaultReassembleAlgorithm
import ModelingToolkit: parameters
import SciMLBase
using SciMLBase: remake

export StateEstimationProblem, StateEstimationSolution, get_filter, propagate_distribution, EstimatedOutput, KalmanFilter
export remake, parameter_setter, get_parameters

ModelingToolkit.parameters(f::LowLevelParticleFilters.AbstractFilter) = LowLevelParticleFilters.parameters(f)

# Results of partially_linear_model, computed when first used and shared by problems created by remake
struct StructureCache
    lock::ReentrantLock
    models::Dict{Any,Any}
end
StructureCache() = StructureCache(ReentrantLock(), Dict())

struct StateEstimationProblem
    model
    iosys
    inputs
    outputs
    disturbance_inputs
    state
    nx::Int
    nu::Int
    ny::Int
    nw::Int
    na::Int
    x_inds::Vector{Int}
    a_inds::Vector{Int}
    f
    f_cont
    g
    ps
    p
    df
    dg
    d0
    Ts
    names
    structure::StructureCache
end
StateEstimationProblem(args::Vararg{Any,23}) = StateEstimationProblem(args..., StructureCache())

# Static arrays are used for small outputs only, the compilation time of operations on static matrices increases rapidly with the size of the matrices.
const MAX_STATIC_OUTPUTS = 10
use_static_output(ny) = 0 < ny <= MAX_STATIC_OUTPUTS

_noise_dimension(d) = hasproperty(d, :Σ) ? size(d.Σ, 1) : d isa MultivariateDistribution ? length(d) : nothing

# The dimensions are verified, since the UnscentedKalmanFilter accepts a noise covariance matrix of any size
function check_noise_dimensions(df, dg, nw, ny)
    n = _noise_dimension(df)
    n === nothing || n == nw || throw(ArgumentError("The distribution `df` has dimension $n, but the number of disturbance inputs is $nw. `df` is the distribution of the `disturbance_inputs`, not of the state." *
        (nw == 0 ? " A model without disturbance inputs has no dynamics noise: add a disturbance input to each equation that is subject to noise, or provide a distribution of dimension 0, `SimpleMvNormal(SMatrix{0,0,Float64}())`." : "")))
    n = _noise_dimension(dg)
    n === nothing || n == ny || ny == 0 || throw(ArgumentError("The distribution `dg` has dimension $n, but the number of outputs is $ny."))
    nothing
end

function solve_initialization(initprob)
    try
        solve(initprob)
    catch e
        e isa SciMLBase.NoDefaultAlgorithmError || rethrow()
        throw(ArgumentError("The initialization problem (`init = true`) requires a solver for systems of equations, and no package that provides one is loaded. Load, e.g., NonlinearSolve with `using NonlinearSolve`."))
    end
end

"""
    StateEstimationProblem(model, inputs, outputs; disturbance_inputs, discretization, Ts, df, dg, x0map=[], pmap=[], init=false)

A structure representing a state-estimation problem.

## Arguments:
- `model`: An MTK ODESystem model, this model must not have undergone structural simplification.
- `inputs`: The inputs to the dynamical system, a vector of symbolic variables that must be of type `@variables`.
- `outputs`: The outputs of the dynamical system, a vector of symbolic variables that must be of type `@variables`.
- `disturbance_inputs`: The disturbance inputs to the dynamical system, a vector of symbolic variables that must be of type `@variables`. These disturbance inputs indicate where dynamics noise ``w`` enters the system. The probability distribution ``d_f`` is defined over these variables.
- `discretization`: A function `discretization(f_cont, Ts, x_inds, alg_inds, nu) = f_disc` that takes a continuous-time dynamics function `f_cont(x,u,p,t)` and returns a discrete-time dynamics function `f_disc(x,u,p,t)`. `x_inds` is the indices of differential state variables, `alg_inds` is the indices of algebraic variables, and `nu` is the number of inputs.
- `Ts`: The discretization time step.
- `df`: The probability distribution of the dynamics noise ``w``. When using Kalman-type estimators, this must be a `MvNormal` or `SimpleMvNormal` distribution.
- `dg`: The probability distribution of the measurement noise ``e``. When using Kalman-type estimators, this must be a `MvNormal` or `SimpleMvNormal` distribution.
- `x0map`: A dictionary mapping symbolic variables to their initial values. If a variable is not provided, it is assumed to be initialized to zero. The value can be a scalar number, in which case the covariance of the initial state is set to `σ0^2*I(nx)`, and the value can be a `Distributions.Normal`, in which case the provided distributions are used as the distribution of the initial state. When passing distributions, all state variables must be provided values.
- `σ0`: The standard deviation of the initial state. This is used when `x0map` is not provided or when the values in `x0map` are scalars.
- `pmap`: A dictionary mapping symbolic variables to their values. If a variable is not provided, it is assumed to be initialized to zero.
- `init`: If `true`, the initial state is computed using an initialization problem. If `false`, the initial state is computed using the `get_u0` function.
- `warn_initialize_determined`: Passed on to the internal `InitializationProblem`/`ODEProblem` construction, default matches MTK's `true`.
- `static`: If `true` (default), static arrays are used for the state and the covariance matrix, and the output function `prob.g` returns an `SVector` if the covariance matrix of `dg` is a static array or the number of outputs is at most $(MAX_STATIC_OUTPUTS). Otherwise, or if there are no outputs, `prob.g` returns a `Vector`. Use `static = false` for models with a large state dimension, for which the compilation time with static arrays is long.
- `split`: If `false` (default), the parameter object `prob.p` is a tuple in which the first entries are the values of `prob.ps`, possibly followed by additional entries, such as initial values. If `true`, it is of type `ModelingToolkit.MTKParameters`, which is required for models with struct-valued parameters, for models in which the dynamics or the outputs depend on the initial value of a variable, `Initial(x)`, and for models with array-valued parameters unless `init = true`.
- `inline_linear_sccs`: If `true` (default), algebraic equations that are linear in the algebraic variables, e.g., accelerations determined by a mass matrix, are solved as a part of the dynamics. The corresponding variables are then not a part of the state. This can fail for models with nonlinear algebraic equations, for which ModelingToolkit may report a cycle in the equations. If `false`, these equations may remain as algebraic equations, which requires a filter that supports them, such as the `DAEUnscentedKalmanFilter`. The option has no effect if `model` is already compiled, or if the keyword argument `reassemble_alg` of `mtkcompile` is provided.
- `xscalemap`: A dictionary mapping state variables to scaling factors. This is used to scale the state variables during integration to improve numerical stability. If a variable is not provided, it is assumed to have a scaling factor of 1.0. If provided, `discretization` is a function with signature `discretization(f_cont, Ts, x_inds, alg_inds, nu, scale_x)` where `scale_x` is a vector of scaling factors for the state variables.

## Usage:
Pseudocode
```julia
prob      = StateEstimationProblem(...)
kf        = get_filter(prob, ExtendedKalmanFilter)      # or UnscentedKalmanFilter
filtersol = forward_trajectory(kf, u, y)
sol       = StateEstimationSolution(filtersol, prob)   # Package into higher-level solution object
plot(sol, idxs=[prob.state; prob.outputs; prob.inputs]) # Plot the solution
```
"""
function StateEstimationProblem(model, inputs, outputs; disturbance_inputs, discretization, Ts, df, dg, x0map=[], pmap=[], σ0 = 1e-4, init=false, static=true, split = false, simplify=false, force_SA=true, inline_linear_sccs = true, xscalemap = nothing, warn_initialize_determined=true, kwargs...)

    # We always generate two versions of the dynamics function, the difference between them is that one has a signature augmented with disturbance inputs w, f(x,u,p,t,w), and the other does not, f(x,u,p,t).
    # The particular filter used for estimation dictates which version of the dynamics function will be used.
    if !ModelingToolkit.isscheduled(model)
        reassemble_alg = DefaultReassembleAlgorithm(; inline_linear_sccs, analytical_linear_scc_limit = 1)
        model = mtkcompile(model; inputs, outputs, disturbance_inputs, simplify, split, reassemble_alg, kwargs...)
    end
    f, x_sym, ps, iosys = generate_control_function(model, inputs, disturbance_inputs; simplify, split, force_SA, disturbance_argument=false, kwargs...);
    f_aug, _ = generate_control_function(model, inputs, disturbance_inputs; simplify, split, force_SA, disturbance_argument=true, kwargs...);

    nx = length(x_sym)
    ny = length(outputs)
    nu = length(inputs)
    nw = length(disturbance_inputs)
    na = count(ModelingToolkit.is_alg_equation, equations(iosys))
    x_inds = findall(ModelingToolkit.isdiffeq, equations(iosys))
    a_inds = findall(!ModelingToolkit.isdiffeq, equations(iosys))

    f_cont = FCont(f[1].f_oop, f_aug[1].f_oop)


    static_R2 = ny > 0 && hasproperty(dg, :Σ) && parent(dg.Σ) isa StaticArray # The parent of, e.g., Diagonal is the array of its elements
    output_type = static && (static_R2 || use_static_output(ny)) ? SVector : Array
    g = output_function(iosys, outputs, inputs, disturbance_inputs, ps; checkbounds=true, output_type)

    # Handle initial distribution
    pmap = merge(Dict(disturbance_inputs .=> 0.0), Dict(pmap)) # Make sure disturbance inputs are initialized to zero if they are not explicitly provided in pmap
    x0map = collect(x0map)
    if !isempty(x0map)
        is_dist = map(p -> p[2] isa Distribution, x0map)
        if any(is_dist) && !all(is_dist)
            error("x0map must contain either only Distribution values or only scalar values, got a mix. Offending entries: $([p for (p, d) in zip(x0map, is_dist) if d != is_dist[1]])")
        end
        dists = all(is_dist)
    else
        dists = false
    end
    if dists
        stdmap = map(x0map) do (sym, dist)
            sym => dist.σ
        end |> Dict
        x0map = map(x0map) do (sym, dist)
            sym => dist.μ
        end
    end

    # Merge x0map and pmap into a single op mapping for InitializationProblem
    op = Dict(x0map)
    inputmap = Dict([inputs .=> 0.0; disturbance_inputs .=> 0.0]) # Ensure inputs are initialized to zero if not provided
    # Work arrays used for the solution of linear systems of equations as a part of the dynamics (inline_linear_sccs = true)
    work_arrays = SymbolicUtils.getmetadata(iosys, ModelingToolkitBase.DiffCacheParams, Dict{Any,Int}())
    # If init = false, the values in the parameter object are ordered as parameters(iosys), while the generated functions use the order
    # of ps. The work arrays are inserted at their positions in ps below
    if !init && !ModelingToolkit.is_split(iosys) && !all(((pi, qi),) -> isequal(pi, qi) || haskey(work_arrays, Symbolics.unwrap(pi)), zip(ps, parameters(iosys)))
        list(v) = join(v, ", ")
        throw(ArgumentError("The model was compiled with the inputs ($(list(ModelingToolkit.inputs(iosys)))), which differ from the inputs and disturbance inputs of the problem, ($(list([inputs; disturbance_inputs]))). This is not supported for `split = false`, since the values of the parameters would be read from the wrong elements of the parameter object. Compile the model with the same inputs as those of the problem, or with `split = true`."))
    end
    check_noise_dimensions(df, dg, nw, ny)
    op = merge(inputmap, op, pmap, Dict(k => 0.0 for k in keys(work_arrays)))
    if init
        initprob = ModelingToolkit.InitializationProblem(iosys, 0.0, op; warn_initialize_determined)
        initsol = solve_initialization(initprob)
        # Read parameters from the solution, not the problem: initialization may solve
        # for parameter values, in which case initprob.ps[p] returns the pre-solve guess.
        if ModelingToolkit.is_split(iosys)
            values = Dict(pi => initsol.ps[pi] for pi in parameters(iosys) if !haskey(work_arrays, pi))
            p = ModelingToolkit.ODEProblem(iosys, merge(op, values), (0.0, Ts); warn_initialize_determined).p
        else
            p = Tuple(initsol.ps[p] for p in ps)
        end
        x0 = SVector{nx}(initsol[x_sym])
    else
        prob = ModelingToolkit.ODEProblem(iosys, op, (0.0, Ts); warn_initialize_determined)
        x0 = SVector{nx}(prob.u0)
        p0 = prob.p
        # x0 = SVector{nx}(ModelingToolkit.get_u0(iosys, op))
        # p0 = ModelingToolkit.get_p(iosys, op)
        p = p0 isa AbstractVector ? tuple(p0...) : p0
    end

    if !isempty(work_arrays) && p isa Tuple
        p = ntuple(length(p)) do i
            n = i <= length(ps) ? get(work_arrays, Symbolics.unwrap(ps[i]), nothing) : nothing
            n === nothing ? p[i] : WorkArray(ModelingToolkitBase.DiffCache(zeros(n)))
        end
    end

    if dists
        missing_dists = [sym for sym in x_sym if !haskey(stdmap, Num(sym))]
        isempty(missing_dists) || throw(ArgumentError("If `x0map` contains distributions, it must contain a distribution for each variable of the state. Missing: $(join(missing_dists, ", "))." *
            (na > 0 ? " The algebraic variables $(join(x_sym[a_inds], ", ")) are a part of the state." : "")))
        R_mat = diagm([stdmap[Num(sym)]^2 for sym in x_sym])
        d0 = SimpleMvNormal(static ? x0 : Vector(x0), static ? SMatrix{nx,nx}(R_mat) : R_mat)
    else
        R_mat = σ0^2*I(nx)
        d0 = SimpleMvNormal(static ? x0 : Vector(x0), static ? SMatrix{nx,nx}(R_mat) : Matrix(R_mat))
    end

    if xscalemap !== nothing
        scale_x = map(unknowns(iosys)) do sym
            abs(get(xscalemap, sym, 1.0))
        end
        f_disc = discretization(f_cont, Ts, x_inds, a_inds, nu, scale_x)
    else
        f_disc = discretization(f_cont, Ts, x_inds, a_inds, nu)

    end

    names = SignalNames(x = string.(x_sym), u = string.(inputs), y = string.(outputs), name = "")

    prob = StateEstimationProblem(model, iosys, inputs, outputs, disturbance_inputs, x_sym, nx, nu, ny, nw, na, x_inds, a_inds, f_disc, f_cont, g, ps, p, df, dg, d0, Ts, names)
    check_initial_values(f_cont.fa, prob, "dynamics") # Includes the terms that are zero without disturbances
    check_initial_values(g.f, prob, "outputs")
    prob
end

# Array that the generated code writes to when a linear system of equations is solved. Each filter has its own work arrays, such
# that different filters can be used in different threads
const WorkArray = ModelingToolkitBase.DiffCacheAllocatorAPIWrapper
copy_work_arrays(p) = p
copy_work_arrays(p::Tuple) = map(pi -> pi isa WorkArray ? deepcopy(pi) : pi, p)
copy_work_arrays(p::ModelingToolkit.MTKParameters) = isempty(p.caches) ? p : ModelingToolkit.MTKParameters(p.tunable, p.initials, p.discrete, p.constant, p.nonnumeric, deepcopy(p.caches))

# Initial values are parameters, but are not included in ps
function with_initial_parameters(iosys, ps)
    [Symbolics.unwrap.(ps); setdiff(parameters(iosys; initial_parameters = true), parameters(iosys))]
end

# With split = false, the generated functions (x, u, p, t, w) expect the initial values immediately after the values of ps, while
# the parameter object contains the inputs in between, or no initial values if init = true. The generated code is searched for
# elements of p after those of ps
function check_initial_values(f, prob, name)
    (; p, ps) = prob
    f isa RuntimeGeneratedFunction && !ModelingToolkit.is_split(prob.iosys) || return
    prob.nu == prob.nw == 0 && !(p isa Tuple && length(p) == length(ps)) && return
    arguments, body = get_expression(f).args
    reads_initial(e) = e isa Expr && (Meta.isexpr(e, :ref) && e.args[1] === arguments.args[3] && e.args[2] > length(ps) || any(reads_initial, e.args))
    reads_initial(body) && throw(ArgumentError("The $name depend on the initial value of a variable, `Initial(x)`, which requires `split = true`. If the model is already compiled, `split = true` must also be passed to `mtkcompile`."))
    nothing
end

# Output function (x, u, p, t) for which the disturbance inputs are zero. The disturbance inputs may occur in the generated code
# also if the outputs do not depend on them, since the numeric type of the work arrays is determined from all inputs
struct OutputFunction{F,W} <: Function
    f::F
    w0::W
end
(g::OutputFunction)(x, u, p, t) = g.f(x, u, p, t, g.w0)
function output_function(iosys, sym, inputs, disturbance_inputs, ps; kwargs...)
    f = build_explicit_observed_function(iosys, sym; inputs, disturbance_inputs, ps = with_initial_parameters(iosys, ps), disturbance_argument = true, kwargs...)
    OutputFunction(hasproperty(f, :f_oop) ? f.f_oop : f, zeros(SVector{length(disturbance_inputs)}))
end

struct FCont{F,FA}
    f::F
    fa::FA
end
(f::FCont)(x,u,p,t) = f.f(x,u,p,t)
(f::FCont)(x,u,p,t,w) = f.fa(x,u,p,t,w)


# ==============================================================================
## Modification of problems and parameter objects
# ==============================================================================

_numeric_eltype(x::Number) = typeof(x)
_numeric_eltype(x::AbstractArray{<:Number}) = eltype(x)
_numeric_eltype(x::Tuple) = mapreduce(_numeric_eltype, promote_type, x; init=Union{})
_numeric_eltype(p::ModelingToolkit.MTKParameters) = _numeric_eltype((p.tunable, p.initials, p.discrete, p.constant))
_numeric_eltype(x) = Union{}

_cov_eltype(d) = hasproperty(d, :Σ) ? eltype(d.Σ) : Union{}

"""
    remake(prob::StateEstimationProblem; p = prob.p, df = prob.df, dg = prob.dg, d0 = nothing)

Return a copy of `prob` with the parameter object `p`, the dynamics-noise distribution `df`, the measurement-noise distribution `dg` and the initial-state distribution `d0` replaced. No symbolic processing or code generation is performed, the generated functions `prob.f`, `prob.f_cont` and `prob.g` are reused. This makes `remake` suitable for use inside cost functions for parameter and covariance estimation, see [`parameter_setter`](@ref) for construction of `p`.

If `d0 === nothing` (the default), the initial-state distribution `prob.d0` is reused, with its mean and covariance converted to the element type obtained by promoting the element types of `prob.d0`, `df.Σ`, `dg.Σ` and the numeric entries of `p`. This conversion is required when, e.g., `p` contains `ForwardDiff.Dual` numbers, since the filters take the numeric type of their internal state from `d0`. Static arrays are preserved. An explicitly provided `d0` is used as given.

The sample interval `Ts` cannot be changed by `remake` since it is part of the discretized dynamics `prob.f`; construct a new problem to change it.

# Pitfalls
- The mean of `prob.d0` is not recomputed when `p` changes. If the problem was constructed with `init = true`, the initial state solved for during initialization corresponds to the original parameters. Provide a new `d0`, widen the initial covariance, or construct a new problem if the initial state depends on the parameters.
- Parameters solved for during initialization (parameters with binding `missing`) are not recomputed by `remake`, their values in `p` are used as given.
- Bound parameters, i.e., parameters defined as expressions of other parameters, are not part of `p`. They are computed by the generated code and are thus recomputed from the entries of `p`.
"""
function SciMLBase.remake(prob::StateEstimationProblem; p = prob.p, df = prob.df, dg = prob.dg, d0 = nothing)
    check_noise_dimensions(df, dg, prob.nw, prob.ny)
    if d0 === nothing
        d00 = prob.d0
        T = promote_type(eltype(d00.μ), eltype(d00.Σ), _cov_eltype(df), _cov_eltype(dg), _numeric_eltype(p))
        d0 = if T === eltype(d00.μ) && T === eltype(d00.Σ)
            d00
        else
            SimpleMvNormal(T.(d00.μ), T.(d00.Σ))
        end
    end
    StateEstimationProblem(prob.model, prob.iosys, prob.inputs, prob.outputs, prob.disturbance_inputs, prob.state, prob.nx, prob.nu, prob.ny, prob.nw, prob.na, prob.x_inds, prob.a_inds, prob.f, prob.f_cont, prob.g, prob.ps, p, df, dg, d0, prob.Ts, prob.names, prob.structure)
end


"""
    ParameterSetter

Callable object returned by [`parameter_setter`](@ref). `setter(θ)` returns a parameter object with the entries corresponding to the symbols `setter.syms` replaced by the entries of `θ`.
"""
struct ParameterSetter{IDX, P, S}
    p0::P
    syms::S
    inds::Vector{Int}
end

function Base.show(io::IO, s::ParameterSetter)
    print(io, "ParameterSetter(", s.syms, ")")
end

_isarraysym(s) = ModelingToolkit.symbolic_type(s) isa ModelingToolkit.SymbolicIndexingInterface.ArraySymbolic

function _is_array_element(s)
    Symbolics.iscall(s) && Symbolics.operation(s) === getindex
end

_isin(s, collection) = any(x -> isequal(Symbolics.unwrap(x), s), collection)

function _parameter_index(prob::StateEstimationProblem, sym)
    s = Symbolics.unwrap(sym)
    i = findfirst(x -> isequal(Symbolics.unwrap(x), s), prob.ps)
    if i !== nothing
        _isarraysym(s) && throw(ArgumentError("The parameter $s is array-valued. Array-valued parameters are not supported, declare scalar parameters instead."))
        return i
    end
    iosys = prob.iosys
    if _is_array_element(s)
        throw(ArgumentError("The symbol $s is an element of an array-valued parameter. Array-valued parameters are not supported, declare scalar parameters instead."))
    end
    bp = ModelingToolkit.bound_parameters(iosys)
    if _isin(s, bp)
        binding = get(ModelingToolkit.bindings(iosys), s, nothing)
        bstr = binding === nothing ? "" : " (bound to $binding)"
        throw(ArgumentError("The parameter $s is a bound parameter$bstr. Its value is computed from other parameters by the generated code and it is not part of the parameter object. Set the parameters it depends on instead."))
    end
    if _isin(s, prob.inputs)
        throw(ArgumentError("The symbol $s is an input of the problem, not a parameter. Inputs are provided to the filter through the input signal `u`."))
    end
    if _isin(s, prob.disturbance_inputs)
        throw(ArgumentError("The symbol $s is a disturbance input of the problem, not a parameter. The distribution of the disturbance inputs is given by `df`, use `remake(prob; df)` to change it."))
    end
    if _isin(s, prob.state)
        throw(ArgumentError("The symbol $s is a state variable of the problem, not a parameter. The distribution of the initial state is given by `d0`, use `remake(prob; d0)` to change it."))
    end
    if _isin(s, ModelingToolkit.observables(iosys))
        throw(ArgumentError("The symbol $s is an observed variable of the problem, not a parameter."))
    end
    # A symbol obtained from a model that was not completed is namespaced with the name of the model
    name = string(s)
    if occursin('₊', name)
        stripped = split(name, '₊'; limit=2)[2]
        j = findfirst(x -> string(x) == stripped, prob.ps)
        if j !== nothing
            throw(ArgumentError("The symbol $s was not found among the parameters of the problem, but the parameter $(prob.ps[j]) was. The symbol was likely obtained from a model that was not completed, refer to the parameter as `complete(model).$stripped` instead."))
        end
    end
    throw(ArgumentError("The symbol $s was not found among the parameters of the problem, prob.ps = $(prob.ps). The parameter may have been eliminated during structural simplification, or the symbol may have been obtained from a model that was not completed, in which case the parameter has to be referred to through `complete(model)`."))
end

function _parameter_indices(prob::StateEstimationProblem, syms)
    p = prob.p
    p isa Union{Tuple, AbstractVector} || throw(ArgumentError("The parameter object `prob.p` must be a `Tuple` or an `AbstractVector`, got $(typeof(p)). Parameter objects of other types are obtained when the problem is constructed with `split = true`, for which `ModelingToolkit.setp_oop(prob.iosys, syms)(prob.p, θ)` returns a parameter object with new values. If all parameters are scalar numbers, the problem can also be constructed with `split = false` (the default)."))
    syms = syms isa Union{AbstractVector, Tuple} ? collect(syms) : [syms]
    for (j, s) in enumerate(syms)
        for k in 1:j-1
            isequal(Symbolics.unwrap(syms[k]), Symbolics.unwrap(s)) && throw(ArgumentError("The symbol $s appears more than once in `syms`."))
        end
    end
    inds = Int[_parameter_index(prob, s) for s in syms]
    ps = prob.ps
    length(p) >= length(ps) || throw(ArgumentError("The parameter object `prob.p` has length $(length(p)), which is smaller than the number of parameters length(prob.ps) = $(length(ps)). The correspondence between `prob.p` and `prob.ps` cannot be established."))
    # The entries of p correspond to the entries of ps only if array-valued parameters are not flattened into p
    for k in 1:(isempty(inds) ? 0 : maximum(inds))
        if _isarraysym(Symbolics.unwrap(ps[k])) && !(p[k] isa AbstractArray)
            throw(ArgumentError("The parameter object `prob.p` stores the array-valued parameter $(ps[k]) in flattened form, the correspondence between `prob.p` and `prob.ps` cannot be established. Array-valued parameters are not supported, declare scalar parameters instead."))
        end
    end
    syms, inds
end

"""
    setter = parameter_setter(prob::StateEstimationProblem, syms)
    p = setter(θ)

Return a callable object that maps a parameter vector `θ` to a parameter object for `prob`. The returned parameter object is a copy of `prob.p` with the entries corresponding to the symbolic parameters `syms` replaced by the corresponding entries of `θ`, such that `length(θ) == length(syms)`. The result is intended to be passed to [`remake`](@ref) or to the `p` keyword of [`get_filter`](@ref), e.g.,
```julia
setter = parameter_setter(prob, [cmodel.c, cmodel.k])
filt = get_filter(remake(prob; p = setter(θ)), UnscentedKalmanFilter)
```

The returned parameter object has the same container type as `prob.p`. If `prob.p` is a `Tuple` (the default), the entries that are not replaced are kept as they are, and the replaced entries take the types of the entries of `θ`, which makes the setter suitable for use with automatic differentiation, e.g., using `ForwardDiff`. The construction of the tuple is type stable. If `prob.p` is an `AbstractVector`, a copy with the element type promoted to accommodate the entries of `θ` is returned.

The symbols in `syms` are given as symbolic variables of the completed model, e.g., `complete(model).k`. Bound parameters (parameters defined as expressions of other parameters), inputs, disturbance inputs, state variables, observed variables and array-valued parameters are not supported and result in an `ArgumentError`. Bound parameters are recomputed from the parameters they depend on by the generated code.

See also [`get_parameters`](@ref) to obtain the current values of the parameters, e.g., as an initial guess for `θ`.
"""
function parameter_setter(prob::StateEstimationProblem, syms)
    syms, inds = _parameter_indices(prob, syms)
    p0 = prob.p
    if p0 isa Tuple
        IDX = ntuple(length(p0)) do i
            j = findfirst(==(i), inds)
            j === nothing ? 0 : j
        end
    else
        IDX = nothing
    end
    ParameterSetter{IDX, typeof(p0), typeof(syms)}(p0, syms, inds)
end

"""
    get_parameters(prob::StateEstimationProblem, syms)

Return a vector containing the current values of the parameters `syms` in `prob.p`. The result is, e.g., useful as an initial guess for the parameter vector `θ` passed to a setter obtained from [`parameter_setter`](@ref). The same restrictions on `syms` as for `parameter_setter` apply.
"""
function get_parameters(prob::StateEstimationProblem, syms)
    _, inds = _parameter_indices(prob, syms)
    [prob.p[i] for i in inds]
end

@noinline function _throw_length_mismatch(s::ParameterSetter, θ)
    throw(ArgumentError("The parameter vector has length $(length(θ)), but the setter was constructed for $(length(s.inds)) parameters $(s.syms)."))
end

function (s::ParameterSetter)(θ)
    length(θ) == length(s.inds) || _throw_length_mismatch(s, θ)
    _set_parameters(s, θ)
end

@generated function _set_parameters(s::ParameterSetter{IDX, <:Tuple}, θ) where IDX
    exprs = [IDX[i] == 0 ? :(p0[$i]) : :(θ[$(IDX[i])]) for i in eachindex(IDX)]
    quote
        p0 = s.p0
        tuple($(exprs...))
    end
end

function _set_parameters(s::ParameterSetter{nothing, <:AbstractVector}, θ)
    T = promote_type(eltype(s.p0), _numeric_eltype(θ))
    p = similar(s.p0, T)
    copyto!(p, s.p0)
    for (j, i) in enumerate(s.inds)
        p[i] = θ[j]
    end
    p
end


# Covariance of the contribution of the disturbance inputs to the state at the end of a sample interval. The types of the fields are
# concrete, which is required for evaluation without memory allocations
struct DisturbanceCovariance{F,RT,WT} <: Function
    f::F
    Rw::RT
    w0::WT
end
function (R1::DisturbanceCovariance)(x, u, p, t)
    Bw = ForwardDiff.jacobian(w -> R1.f(promote_type(eltype(w), eltype(x)).(x), u, p, t, w), R1.w0)
    Bw * R1.Rw * Bw'
end

# Whether the disturbance inputs contribute to the state at the end of a sample interval with a gain that depends on parameters only. This
# is the case if the disturbance inputs, and all state variables that they affect directly or through other state variables, enter the
# differential equations linearly with coefficients that depend on parameters only
function has_constant_noise_gain(prob)
    @lock prob.structure.lock get!(prob.structure.models, :constant_noise_gain) do
        prob.na == 0 || return false
        x, u, w = map(v -> Symbolics.SymbolicT[unwrap(vi) for vi in v], (prob.state, prob.inputs, prob.disturbance_inputs))
        equations = Dict{Any,Any}(unwrap(only(SymbolicUtils.arguments(unwrap(eq.lhs)))) => eq.rhs for eq in ModelingToolkit.full_equations(prob.iosys))
        all(xi -> haskey(equations, xi), x) || return false
        affected, unaffected = w, x
        while true
            is_affected = depends_on(affected)
            new = filter(xi -> is_affected(equations[xi]), unaffected)
            isempty(new) && break
            affected, unaffected = [affected; new], filter(xi -> !is_affected(equations[xi]), unaffected)
        end
        rhs = [equations[xi] for xi in affected[length(w)+1:end]]
        signals = [x; u; unwrap(ModelingToolkit.get_iv(prob.iosys))]
        isempty(rhs) || _affine_form(rhs, affected, depends_on(affected), depends_on(signals)) !== nothing
    end
end

function warn_algebraic_equations(prob, name)
    prob.na == 0 && return
    @warn "The model contains $(prob.na) algebraic equation(s), and the $name treats the algebraic variables $(join(prob.state[prob.a_inds], ", ")) as independent state variables. In general, the estimates do not satisfy the algebraic equations and may be incorrect. Use a DAEUnscentedKalmanFilter, or solve the algebraic equations inside the model, e.g., by a function registered using `@register_symbolic`." maxlog = 1 _id = Symbol(name, :_algebraic_equations)
end

"""
    get_filter(prob::StateEstimationProblem, ::Type{ExtendedKalmanFilter}; p = prob.p, constant_R1 = nothing, kwargs)
    get_filter(prob::StateEstimationProblem, ::Type{UnscentedKalmanFilter}; p = prob.p, kwargs)

Instantiate a filter from a state-estimation problem. `kwargs` are sent to the filter constructor.

The parameter object `p` is stored in the filter and defaults to `prob.p`. If `R1` of the `ExtendedKalmanFilter` is constant, `p` is also used to compute it. The keyword `p` does not affect the initial-state distribution `prob.d0`, from which the filter takes the numeric type of its internal state. If `p` contains, e.g., `ForwardDiff.Dual` numbers, use `get_filter(remake(prob; p), ...)` instead, see [`remake`](@ref).

The dynamics noise covariance matrix of the `ExtendedKalmanFilter` is ``R_1 = B_w Σ_w B_w^T``, where ``B_w = ∂f/∂w`` is the Jacobian of the discretized dynamics with respect to the disturbance inputs `w`, and ``Σ_w`` is the covariance of `prob.df`. The argument `constant_R1` determines when `R1` is computed:
- `nothing` (default): Once if the equations of the model imply that ``B_w`` depends on parameters only, otherwise in each time step.
- `true`: Once, at the mean of `prob.d0` and `u = 0`. This reduces the time per step, but is an approximation if ``B_w`` depends on the state, the input or time. ``B_w`` includes the propagation of the disturbance through the dynamics during the sample interval, and is therefore not constant for most nonlinear models, even if the disturbance is added to a derivative.
- `false`: In each time step.
The field `R1` of the filter is a matrix if it is computed once, otherwise a function `R1(x, u, p, t)`. Functions that require a matrix, such as `autotune_covariances`, require `constant_R1 = true`.

The `UnscentedKalmanFilter` propagates the disturbance inputs through the dynamics using augmented sigma points, its `R1` is the covariance of `prob.df`, of size `nw × nw`. Outputs that are linear in the state and the inputs result in a `LinearMeasurementModel`, unless options of the unscented measurement update (`innovation`, `mean`, `cov` or `cross_cov`) are provided.

Use the `DAEUnscentedKalmanFilter` for models with algebraic equations. See [Dynamics noise](@ref) for the relation between `prob.df` and the noise of the state for each filter.
"""
function get_filter(prob::StateEstimationProblem, ::Type{ExtendedKalmanFilter}; p = prob.p, constant_R1 = nothing, kwargs...)
    check_outputs(prob)
    warn_algebraic_equations(prob, "ExtendedKalmanFilter")
    R1 = DisturbanceCovariance(prob.f, prob.df.Σ, zeros(SVector{prob.nw}))
    if constant_R1 === nothing ? has_constant_noise_gain(prob) : constant_R1
        R1 = R1(mean(prob.d0), zeros(prob.nu), p, 0.0)
    end
    ExtendedKalmanFilter(prob.f, prob.g, R1, prob.dg.Σ, prob.d0; prob.Ts, prob.nu, prob.ny, prob.nx, p = copy_work_arrays(p), names = SignalNames(prob.names, "EKF"), kwargs...)
end

# C and D if the outputs are equal to C*x + D*u, where C and D depend on parameters only, otherwise nothing. Matrices that contain
# parameters are functions of (x, u, p, t)
function linear_output_matrices(prob)
    y = check_outputs(prob)
    static = mean(prob.d0) isa StaticVector
    @lock prob.structure.lock get!(prob.structure.models, (:linear_output_matrices, static)) do
        prob.ny > 0 || return nothing
        x, u = map(v -> Symbolics.SymbolicT[unwrap(vi) for vi in v], (prob.state, prob.inputs))
        t = unwrap(ModelingToolkit.get_iv(prob.iosys))
        signals = depends_on([u; t])
        output_part = _affine_form(y, x, depends_on(x), signals)
        output_part === nothing && return nothing
        C, c = output_part
        D = 0
        if !isempty(u)
            input_part = _affine_form(c, u, depends_on(u), signals)
            input_part === nothing && return nothing
            D, c = input_part
        end
        all(_is_zero, c) || return nothing
        map((C, D)) do M
            M isa Number && return M
            values = SymbolicUtils.unwrap_const.(unwrap.(M))
            if all(v -> v isa Real, values)
                return static ? SMatrix{size(M)...}(float.(values)) : float.(values)
            end
            f = generate_function(prob.iosys, M, (), u, prob.ps, t; static)
            (x, u, p, t) -> f(u, p, t)
        end
    end
end

function get_filter(prob::StateEstimationProblem, ::Type{UnscentedKalmanFilter}; p = prob.p, kwargs...)
    check_outputs(prob)
    warn_algebraic_equations(prob, "UnscentedKalmanFilter")
    # The options of the unscented measurement update have no effect with a LinearMeasurementModel
    sigma_points = any(in((:innovation, :mean, :cov, :cross_cov, :ne, :static)), keys(kwargs))
    matrices = sigma_points ? nothing : linear_output_matrices(prob)
    noise = matrices === nothing ? (prob.g, prob.df.Σ, prob.dg.Σ) : (LinearMeasurementModel(matrices..., prob.dg.Σ; prob.ny), prob.df.Σ)
    UnscentedKalmanFilter{false,false,true,false}(prob.f, noise..., prob.d0; prob.Ts, prob.nu, prob.ny, prob.nx, p = copy_work_arrays(p), names = SignalNames(prob.names, "UKF"), kwargs...)
end

"""
    get_filter(prob::StateEstimationProblem, ::Type{DAEUnscentedKalmanFilter}; constraint_solver, p = prob.p, kwargs...)

Instantiate a `DAEUnscentedKalmanFilter` from a state-estimation problem built around an MTK model
with algebraic equations. The package auto-generates `get_x_z`, `build_xz`, and the algebraic
`residual` callback from the equation/unknown splitting that MTK produced during `mtkcompile`.

The user must supply:
- `constraint_solver`: a callable `(f, z0) -> z` that solves `f(z) ≈ 0`. Typically
  `LowLevelParticleFilters.scimlbase_solver(SimpleNewtonRaphson(); reltol=1e-12)`.

The `discretization` callback passed to `StateEstimationProblem` must be a DAE-aware integrator
such as `SeeToDee.Trapezoidal(f, Ts, x_inds, a_inds, nu)` or `SeeToDee.SimpleColloc(...)` —
the resulting `prob.f` is forwarded directly as the DAE UKF's `dynamics`.

The parameter object `p` defaults to `prob.p`. It is stored in the filter and used to compute
`Bw` below. See [`remake`](@ref) for replacement of the parameters of the problem.

The number of disturbance inputs `nw` may differ from the differential-state count `nx_diff`:

- When `nw == nx_diff`, `prob.df.Σ` is used directly as the process-noise covariance on the
  differential state (treated as variance-per-step). This is the natural convention when each
  disturbance input maps 1-to-1 onto one differential state.
- When `nw != nx_diff`, the wrapper linearizes the *continuous-time* RHS `prob.f_cont` w.r.t. the
  disturbance inputs to obtain `Bw = ∂(f_cont)/∂w` (size `nx_diff × nw`), and uses
  `R1_diff = Bw · prob.df.Σ · Bwᵀ` as the effective process-noise covariance on the differential
  state. `Bw` is a "select" matrix in the typical case where each `w_i` enters one force
  equation directly: a row of zeros for kinematic-relation states like `D(x) = vx`, and a 1 on
  whichever input drives a given force equation. So `prob.df.Σ` keeps its variance-per-step
  interpretation — it just gets routed onto the diff states whose RHS actually contains a
  disturbance input. This is necessary for index-3 mechanical systems with `dim Q ≥ 2`, where
  only the lowest-order (force) equations admit Pantelides-safe noise placement (typically
  `nw = dim Q + 1 < nx_diff`).

Initial state should be on the constraint manifold; pass `init=true` to `StateEstimationProblem`
or provide a consistent `x0map`.
"""
function get_filter(prob::StateEstimationProblem, ::Type{DAEUnscentedKalmanFilter};
                    constraint_solver, p = prob.p, kwargs...)
    prob.na > 0 || error("Model has no algebraic equations; use UnscentedKalmanFilter instead. Algebraic equations that are linear in the algebraic variables are solved as a part of the dynamics unless the problem is created with `inline_linear_sccs = false`.")
    check_outputs(prob)
    nx_diff = length(prob.x_inds)

    xi_sv = SVector{nx_diff}(prob.x_inds)
    ai_sv = SVector{prob.na}(prob.a_inds)
    nx_total = prob.nx

    build_lookup = ntuple(nx_total) do i
        j = findfirst(==(i), prob.x_inds)
        j !== nothing ? (true, j) : (false, findfirst(==(i), prob.a_inds))
    end

    get_x_z = let xi = xi_sv, ai = ai_sv
        xz -> (xz[xi], xz[ai])
    end
    build_xz = let lookup = build_lookup, n = nx_total
        (x, z) -> SVector{n}(ntuple(i -> (@inbounds (lookup[i][1] ? x[lookup[i][2]] : z[lookup[i][2]])), n))
    end
    residual = let f_cont = prob.f_cont, ai = ai_sv, bxz = build_xz
        (x, z, u, p, t) -> f_cont(bxz(x, z), u, p, t)[ai]
    end

    xz0 = mean(prob.d0)
    # When nw == nx_diff, use df.Σ directly as the state-noise covariance per step.
    # When they differ, project disturbance-input noise onto the differential state
    # via the discretized dynamics Jacobian Bw = ∂(prob.f)/∂w evaluated at the IC.
    R1_diff = if prob.nw == nx_diff
        prob.df.Σ
    else
        w0 = SVector(zeros(prob.nw)...)
        # Use the CONTINUOUS-time noise gain Bw = ∂(f_cont)/∂w, not the discrete
        # one ∂(f_disc)/∂w ≈ Ts·∂(f_cont)/∂w. With the discrete Jacobian,
        # Bw·R1·Bw' picks up a Ts² factor that collapses the effective state
        # noise. The continuous gain treats prob.df.Σ as the per-step variance
        # of the disturbance input — matching the nw==nx_diff convention where
        # df.Σ is used directly as the state-noise covariance per step. The
        # continuous form also makes Bw a simple "select" matrix (entry 1
        # where w_i appears in D(state_j) — entry 0 elsewhere), so the
        # projection puts R1's variance directly on the relevant diff states.
        Bw = ForwardDiff.jacobian(w -> prob.f_cont(promote_type(eltype(w), eltype(xz0)).(xz0), zeros(prob.nu), p, 0.0, w)[xi_sv], w0)
        M = Bw * prob.df.Σ * Bw'
        # Symmetrize (StaticArrays cholesky enforces exact Hermitian, and the
        # triple product picks up floating-point asymmetry on the order of
        # eps()·norm(M)). When nw < nx_diff the projection is rank-deficient
        # (rank ≤ nw); add a small diagonal regularizer to keep it strictly PD
        # so the filter's cholesky succeeds. ε is scaled to the trace so it's
        # imperceptible relative to the physical noise.
        Msym = (M + M') / 2
        ε = sqrt(eps(eltype(Msym))) * tr(Msym) / nx_diff
        Msym + ε * I
    end
    Σ_diff = prob.d0.Σ[xi_sv, xi_sv]
    d0_diff = SimpleMvNormal(xz0[xi_sv], Σ_diff)

    DAEUnscentedKalmanFilter(prob.f, prob.g, residual, get_x_z, build_xz,
                             R1_diff, prob.dg.Σ, d0_diff;
                             xz0, nu=prob.nu, ny=prob.ny, Ts=prob.Ts, p = copy_work_arrays(p),
                             constraint_solver,
                             names = SignalNames(prob.names, "DAEUKF"),
                             kwargs...)
end


"""
    StateEstimationSolution(kfsol, prob)

A solution object that provides symbolic indexing to a `KalmanFilteringSolution` object.

## Fields:
- `sol`:  a `KalmanFilteringSolution` object.
- `prob`: a `StateEstimationProblem` object.

## Example
```julia
sol = StateEstimationSolution(kfsol, prob)
sol[model.x]                 # Index with a variable
sol[model.y^2]               # Index with an expression
sol[model.y^2, dist=true]    # Obtain the posterior probability distribution of the provided expression
sol[model.y^2, Nsamples=100] # Draw 100 samples from the posterior distribution of the provided expression
```
"""
struct StateEstimationSolution # <: ModelingToolkit.SciMLBase.AbstractTimeseriesSolution
    sol
    prob
end

function Base.getproperty(sol::StateEstimationSolution, s::Symbol)
    s ∈ fieldnames(typeof(sol)) && return getfield(sol, s)
    innersol = getfield(sol, :sol)
    if s ∈ propertynames(innersol)
        return getproperty(innersol, s)
    else
        throw(ArgumentError("$(typeof(sol)) has no property named $s"))
    end
end

Base.propertynames(sol::StateEstimationSolution) = (fieldnames(typeof(sol))..., propertynames(getfield(sol, :sol))...)

"""
    EstimatedOutput(kf, prob, sym)

Create an output function that can be called like
```
g(x::Vector,    u, p, t)     # Compute an output
g(xR::MvNormal, u, p, t)     # Compute an output distribution given input distribution xR
g(kf,           u, p, t)     # Compute an output distribution given the current state of an AbstractKalmanFilter
```

## Arguments:
- `kf`: A Kalman type filter
- `prob`: A `StateEstimationProblem` object
- `sym`: A symbolic expression or vector of symbolic expressions that the function should output.
"""
struct EstimatedOutput{KF, P, G}
    kf::KF
    prob::P
    g::G
    function EstimatedOutput(kf, prob, sym)
        output_type = prob.d0.μ isa StaticArray && sym isa Vector{Num} && use_static_output(length(sym)) ? SVector : Array
        g = output_function(prob.iosys, sym, prob.inputs, prob.disturbance_inputs, prob.ps; output_type)
        check_initial_values(g.f, prob, "outputs")
        new{typeof(kf), typeof(prob), typeof(g)}(kf, prob, g)
    end
end

(gg::EstimatedOutput)(x::AbstractVector, u, p=gg.kf.p, t=gg.kf.t) = gg.g(x, u, p, t)
function (gg::EstimatedOutput)(kf::AbstractKalmanFilter, u,
        p = LowLevelParticleFilters.parameters(kf),
        t = LowLevelParticleFilters.index(kf) * kf.Ts;
        kwargs...)
    x = kf.x
    R = kf.R
    gg(SimpleMvNormal(x,R), u, p, t; kwargs...)
end

function (gg::EstimatedOutput)(xR::SimpleMvNormal, u, p = gg.kf.p, t = gg.kf.t, args...; kwargs...)
    propagate_distribution(gg.g, gg.kf, xR, u, p, t, args...; kwargs...)
end

# For a DAE-UKF solution, `sol.xt`/`sol.Rt` store only the differential
# sub-state (length nx_diff, ordered by `prob.x_inds`); the algebraic variables are
# recovered from the differential ones through the model constraint. So that a
# `StateEstimationSolution` can index *any* variable or expression (not just the
# differential slice), reconstruct the full state trajectory: the mean by
# solving the constraint at the differential mean (warm-started so the
# constraint solver stays on a single branch), and the full covariance by
# pushing the differential `(xt, Rt)` through that same reconstruction map with
# the unscented transform. Because the algebraic variables are deterministic
# functions of the differential ones the full covariance is rank-deficient
# (rank ≤ nx_diff), so a trace-scaled diagonal regularizer keeps it strictly
# positive-definite for downstream cholesky-based output propagation — mirroring
# the convention used in `get_filter`.
function _reconstruct_full_state(prob, sol, f::DAEUnscentedKalmanFilter, xt, Rt)
    timevec = range(0, step=f.Ts, length=length(xt))
    solve_alg(xd, u, t, zseed) =
        f.constraint_solver(zz -> f.residual(xd, zz, u, f.p, t), zseed)
    xt_full = similar(xt, typeof(f.xz))
    Rt_full = Vector{Any}(undef, length(xt))
    z = SVector{prob.na}(prob.d0.μ[prob.a_inds])
    for k in eachindex(xt)
        u, tk = sol.u[k], timevec[k]
        z = solve_alg(xt[k], u, tk, z)               # warm-started mean solve
        xt_full[k] = f.build_xz(xt[k], z)
        sps = LowLevelParticleFilters.sigmapoints(xt[k], Rt[k], f.weight_params; cholesky! = f.cholesky!)
        xzs = [f.build_xz(sp, solve_alg(sp, u, tk, z)) for sp in sps]
        m   = LowLevelParticleFilters.mean_with_weights(weighted_mean, xzs, f.weight_params)
        S   = LowLevelParticleFilters.cov_with_weights(weighted_cov, xzs, m, f.weight_params)
        S = LowLevelParticleFilters.symmetrize(S)
        ε   = sqrt(eps(eltype(S))) * tr(S) / prob.nx
        Rt_full[k] = S + ε*I
    end
    return xt_full, identity.(Rt_full)
end

function Base.getindex(osol::StateEstimationSolution, sym; dist=false, Nsamples::Int = 1, inds=eachindex(osol.sol.xt))
    prob = osol.prob
    sol = osol.sol
    f = sol.f
    smoothing = osol.sol isa LowLevelParticleFilters.KalmanSmoothingSolution
    xt = smoothing ? sol.xT : sol.xt
    Rt = smoothing ? sol.RT : sol.Rt
    # The DAE-UKF stores only the differential sub-state; reconstruct the full
    # state (mean + covariance) so the symbolic indexing below — which assumes
    # `xt` is ordered like `prob.state` and feeds the full state to `g` — works
    # for algebraic states and arbitrary expressions too.
    if f isa DAEUnscentedKalmanFilter
        xt, Rt = _reconstruct_full_state(prob, sol, f, xt, Rt)
    end
    if !dist
        i = findfirst(isequal(sym), prob.state)
        if i !== nothing
            if Nsamples <= 1
                return getindex.(xt, i)
            else
                return [Particles(Nsamples, Normal(xt[t][i], sqrt(Rt[t][i,i])))  for t in inds]
            end
        end
        i = findfirst(isequal(sym), prob.inputs)
        if i !== nothing
            return getindex.(sol.u, i)
        end
    end

    if dist
        g = EstimatedOutput(f, prob, vcat(sym))# ModelingToolkit.build_explicit_observed_function(prob.iosys, vcat(sym); prob.inputs, prob.disturbance_inputs)
        timevec = range(0, step=f.Ts, length=length(xt))
        return [g(SimpleMvNormal(xt[i], Rt[i]), sol.u[i], f.p, timevec[i]) for i in inds]
    end
    g = EstimatedOutput(f, prob, sym) # ModelingToolkit.build_explicit_observed_function(prob.iosys, sym; prob.inputs, prob.disturbance_inputs)
    timevec = range(0, step=f.Ts, length=length(xt))
    if Nsamples <= 1
        [g(xt[i], sol.u[i], f.p, timevec[i]) for i in inds]
    else
        [bymap(x -> g(x, sol.u[i], f.p, timevec[i]), Particles(Nsamples, MvNormal(xt[i], Rt[i]))) for i in inds] # One function call per sample
    end
end

@recipe function solplot(timevec, osol::StateEstimationSolution; prob = osol.prob, idxs=[prob.state; prob.outputs; prob.inputs], Nsamples=1, plotRt=true, σ=1.96, plotRT=true, plotxT=true)
    n = length(idxs)
    layout --> n
    smoothing = osol.sol isa LowLevelParticleFilters.KalmanSmoothingSolution

    plotconf = plotRt || (smoothing && plotRT)
    if plotconf
        dists = osol[vcat(idxs), dist=true]
        y = [mean(d) for d in dists]
        R = [cov(d) for d in dists]
        twoσ = σ .* sqrt.(reduce(hcat, diag.(R))')
    else
        y = osol[vcat(idxs), Nsamples=Nsamples]
    end
    for (i,sym) in enumerate(idxs)
        @series begin
            label --> string(sym)
            sp --> i
            N --> 0 # This turns off particle paths for MCM plots
            if plotconf
                ribbon := twoσ[:,i]
            end
            timevec, getindex.(y, i)
        end
    end
end

@recipe function solplot(osol::StateEstimationSolution)
    sol = osol.sol
    timevec = sol.t
    @series timevec, osol
end


"""
    propagate_distribution(f, kf, dist, args...; kwargs...)

Propagate a probability distribution `dist` through a nonlinear function `f` using the covariance-propagation method of filter `kf`.

## Arguments:
- `f`: A nonlinear function `f(x, args...; kwargs...)` that takes a vector `x` and returns a vector.
- `kf`: A state estimator, such as an `ExtendedKalmanFilter` or `UnscentedKalmanFilter`.
- `dist`: A probability distribution, such as a `MvNormal` or `SimpleMvNormal`.
- `args`: Additional arguments to `f`.
- `kwargs`: Additional keyword arguments to `f`.
"""
function propagate_distribution(f, kf::ExtendedKalmanFilter, x, args...; kwargs...)
    hasproperty(x, :μ) || error("Expected x to be a MvNormal or SimpleMvNormal")
    m,S = mean(x), cov(x)
    C = ForwardDiff.jacobian(m->vcat(f(m, args...; kwargs...)), m) # vcat is a hack to ensure array output
    my = f(m, args...; kwargs...)
    Sy = C * S * C'
    return SimpleMvNormal(my, Sy)
end

function propagate_distribution(f, kf::LowLevelParticleFilters.AbstractUnscentedKalmanFilter, x, args...; kwargs...)
    # Covers both the plain UnscentedKalmanFilter and the DAEUnscentedKalmanFilter
    # — the sigma-point propagation only needs `weight_params` and `cholesky!`,
    # which both carry. For the DAE case `x` is the full reconstructed state
    # distribution produced by `_reconstruct_full_state`.
    hasproperty(x, :μ) || error("Expected x to be a MvNormal or SimpleMvNormal")
    m,S = mean(x), cov(x)
    xs = LowLevelParticleFilters.sigmapoints(m, S, kf.weight_params; cholesky! = kf.cholesky!)
    ys = [f(x, args...; kwargs...) for x in xs]
    my = LowLevelParticleFilters.mean_with_weights(kf.state_mean, ys, kf.weight_params)
    Sy = LowLevelParticleFilters.cov_with_weights(kf.state_cov, ys, my, kf.weight_params)
    return SimpleMvNormal(my, Sy)
end


function has_vars(exprs)
    for expr in exprs
        if !isempty(ModelingToolkit.get_variables(expr))
            return true
        end
    end
    return false
end


# ==============================================================================
## Linear systems
# ==============================================================================
"""
    kf, x_sym, ps, iosys, mats, prob = KalmanFilter(model::System, inputs, outputs; disturbance_inputs, Ts, R1, R2, x0map=[], pmap=[], σ0 = 1e-4, init=false, static=true, split = true, simplify=true, discretize = true, tuplify = true, parametricA = false, parametricB = false, parametricC = false, parametricD = false, parametricR1 = false, parametricR2 = false, warn_initialize_determined = true, kwargs...)

Construct a Kalman filter for a linear MTK ODESystem. No check is performed to verify that the system is truly linear. The matrices are the Jacobians of the equations. For a nonlinear system, they depend on `(x,u,p,t)`, which requires the corresponding `parametric` arguments.

## Returns:
- `kf`: A Kalman filter. Each of the fields `A,B,C,D,R1,R2` is a function of `(x,u,p,t)` if the corresponding `parametric` argument is `true`, otherwise it is a constant matrix.
- `x_sym`: The symbolic state variables of the system.
- `ps`: The symbolic parameters of the system.
- `iosys`: The simplified MTK `System`
- `mats`: A named tuple containing the symbolic system matrices `(A,B,C,D,Bw,Dw)`, where `Bw` and `Dw` are the input matrices corresponding to the disturbance inputs.
- `prob`: A `StateEstimationProblem` object. This problem object does not play quite the same role as when using Unscented or Extended Kalman filters since the filter is created already by this constructor, but the problem object can still be useful for inspecting the simplified MTK system, to create `EstimatedOutput` objects and to make use of the symbolic indexing functionality.

## Arguments:
- `model`: An MTK System model, this model must not have undergone structural simplification.
- `inputs`: The inputs to the dynamical system, a vector of symbolic variables.
- `outputs`: The outputs of the dynamical system, a vector of symbolic variables.
- `disturbance_inputs`: The disturbance inputs to the dynamical system, a vector of symbolic variables. These disturbance inputs indicate where dynamics noise ``w`` enters the system. The probability distribution with covariance ``R_1`` is defined over these variables.
- `Ts`: The discretization time step.
- `R1`: The covariance matrix of the dynamics noise (disturbance inputs) ``w``.
- `R2`: The covariance matrix of the measurement noise ``e``.
- `x0map`: A dictionary mapping symbolic variables to their initial values. If a variable is not provided, the initial value of the model is used, or that determined by the initialization equations if `init = true`. An error is thrown if there is no initial value and `init = false`. The value can be a scalar number, in which case the covariance of the initial state is set to `σ0^2*I(nx)`, and the value can be a `Distributions.Normal`, in which case the provided distributions are used as the distribution of the initial state. When passing distributions, all state variables must be provided values.
- `pmap`: A dictionary mapping symbolic variables to their values.
- `σ0`: The standard deviation of the initial state. This is used unless `x0map` contains distributions.
- `init`: If `true`, the initial state is computed using an initialization problem. If `false`, the initial state is computed using the `get_u0` function.
- `static`: If `true`, static arrays are used for the state and covariance matrix. This can improve performance for small systems.
- `split`: Passed to `mtkcompile`, see the documentation there. If `true` (default), the parameter object `p` is of type `ModelingToolkit.MTKParameters`, which is required if the matrices depend on the initial value of a variable, `Initial(x)`. If `false`, it is a tuple or a vector.
- `simplify`: Passed to `mtkcompile` for the returned `prob`, see the documentation there. It does not affect the filter.
- `discretize`: If `true`, `A` is discretized using zero-order hold if `parametricA = true`, and `B` if `parametricB = true`. Otherwise, i.e., also with the default arguments, the matrix is that of the continuous-time system. If `false`, matrices/functions are generated for the continuous-time system, in which case the user must handle discretization themselves (filtering with a continuous-time system without discretization will yield nonsensical results).
- `parametricA`, `parametricB`, `parametricC`, `parametricD`: If `true`, the corresponding field of the returned filter is a function of `(x,u,p,t)`. If `false` (default), it is a constant matrix, and an error is thrown if the matrix depends on parameters, state variables, inputs or time.
- `parametricR1`: If `true`, the `R1` field of the returned filter, `Bw*R1*Bw'`, is a function of `(x,u,p,t)`. This is required if `Bw` is not constant.
- `parametricR2`: If `true`, the `R2` field of the returned filter, `R2 + Dw*R1*Dw'`, is a function of `(x,u,p,t)`. This is required if `Dw` is not constant.
- `tuplify`: If `true`, the parameter vector `p` is returned as a tuple instead of an array. The argument has no effect if `split = true`, or if `init = true`. This can improve performance for filters with a small number of parameters of heterogeneous types.
- `warn_initialize_determined`: Passed on to the internal `InitializationProblem`/`ODEProblem` construction, see [`StateEstimationProblem`](@ref).
- `kwargs`: Additional keyword arguments passed to `mtkcompile`.
"""
function LowLevelParticleFilters.KalmanFilter(model::System, inputs, outputs; disturbance_inputs, Ts, R1, R2, x0map=[], pmap=[], σ0 = 1e-4, init=false, static=true, split = true, simplify=true, discretize = true, tuplify = true,
    parametricA = false,
    parametricB = false,
    parametricC = false,
    parametricD = false,
    parametricR1 = false,
    parametricR2 = false,
    warn_initialize_determined = true,
    kwargs...)

    # We always generate two versions of the dynamics function, the difference between them is that one has a signature augmented with disturbance inputs w, f(x,u,p,t,w), and the other does not, f(x,u,p,t).
    # The particular filter used for estimation dictates which version of the dynamics function will be used.
    all_inputs = [inputs; disturbance_inputs]

    (; A, B, C, D), iosys = ModelingToolkit.linearize_symbolic(model, all_inputs, outputs; simplify = false, allow_input_derivatives = false, split, kwargs...)
    for mat in (A,B,C,D)
        # This step should not be needed for a linear model that is affine in the disturbance inputs, but for nonlinear models we need to do this to not have the disturbance inputs appear in the matrices
        subs = Dict(disturbance_inputs .=> 0)
        mat .= ModelingToolkit.substitute.(mat, Ref(subs))
    end
    BBw = B
    DDw = D
    B = BBw[:, 1:length(inputs)]
    Bw = BBw[:, length(inputs)+1:end]
    D = DDw[:, 1:length(inputs)]
    Dw = DDw[:, length(inputs)+1:end]
    # If elements of an array are inputs, the array is a parameter of iosys
    input_arrays = [SymbolicUtils.arguments(v)[1] for v in Symbolics.unwrap.(all_inputs) if _is_array_element(v)]
    ps = setdiff(parameters(iosys), all_inputs, input_arrays)
    x_sym = unknowns(iosys)
    function really_unwrap(x)
        r = Symbolics.unwrap(x)
        r isa Number ? r : r.val
    end

    mats = (; A, B, C, D, Bw, Dw)
    if !split && any(M -> _contains_operation(op -> op isa ModelingToolkit.Initial, M), mats)
        throw(ArgumentError("The matrices depend on the initial value of a variable, `Initial(x)`, which requires `split = true`."))
    end
    constantA = !has_vars(A)
    constantB = !has_vars(B)
    constantC = !has_vars(C)
    constantD = !has_vars(D)
    constantBw = !has_vars(Bw)
    constantDw = !has_vars(Dw)
    parametricA || constantA || error("parametricA=false but A depends on (x,u,p,t), A = $(A)")
    parametricB || constantB || error("parametricB=false but B depends on (x,u,p,t), B = $(B)")
    parametricC || constantC || error("parametricC=false but C depends on (x,u,p,t), C = $(C)")
    parametricD || constantD || error("parametricD=false but D depends on (x,u,p,t), D = $(D)")
    parametricR1 || constantBw || error("parametricR1=false but Bw depends on (x,u,p,t), Bw = $(Bw)")
    parametricR2 || constantDw || error("parametricR2=false but Dw depends on (x,u,p,t), Dw = $(Dw)")

    nx = length(x_sym)
    ny = length(outputs)
    nu = length(inputs)
    nw = length(disturbance_inputs)
    na = count(ModelingToolkit.is_alg_equation, equations(iosys))
    na == 0 || error("KalmanFilter only supports ODE systems, found $na algebraic equations. \n", equations(iosys))

    # Handle initial distribution
    pmap = merge(Dict(all_inputs .=> 0.0), Dict(pmap)) # Make sure disturbance inputs are initialized to zero if they are not explicitly provided in pmap
    x0map = collect(x0map)
    if !isempty(x0map)
        is_dist = map(p -> p[2] isa Distribution, x0map)
        if any(is_dist) && !all(is_dist)
            error("x0map must contain either only Distribution values or only scalar values, got a mix. Offending entries: $([p for (p, d) in zip(x0map, is_dist) if d != is_dist[1]])")
        end
        dists = all(is_dist)
    else
        dists = false
    end
    if dists
        stdmap = map(x0map) do (sym, dist)
            sym => dist.σ
        end |> Dict
        x0map = map(x0map) do (sym, dist)
            sym => dist.μ
        end
    end

    # Merge x0map and pmap into a single op mapping for InitializationProblem
    op = Dict(x0map)
    inputmap = Dict(all_inputs .=> 0.0) # Ensure inputs are initialized to zero if not provided
    op = merge(inputmap, op, pmap)
    if init
        initprob = ModelingToolkit.InitializationProblem(iosys, 0.0, op; warn_initialize_determined)
        initsol = solve(initprob)
        # Read parameters from the solution, not the problem: initialization may solve
        # for parameter values, in which case initprob.ps[p] returns the pre-solve guess.
        if split
            values = Dict(pi => initsol.ps[pi] for pi in parameters(iosys))
            p = ModelingToolkit.ODEProblem(iosys, merge(op, values), (0.0, Ts); warn_initialize_determined).p
        else
            p = Tuple(initsol.ps[p] for p in ps)
        end
        x0 = SVector{nx}(initsol[x_sym])
        if split # The initial state may be determined by the initialization equations
            p = ModelingToolkit.setp_oop(iosys, ModelingToolkit.Initial.(x_sym))(p, x0)
        end
    else
        x0 = SVector{nx}(ModelingToolkit.get_u0(iosys, op))
        if split # The parameter object includes the initial values, which are not set by get_p
            p = ModelingToolkit.ODEProblem(iosys, op, (0.0, Ts); warn_initialize_determined).p
        else
            p0 = ModelingToolkit.get_p(iosys, op; split)
            p = tuplify && p0 isa AbstractVector ? tuple((p0)...) : p0
        end
    end

    if dists
        R_mat = diagm([stdmap[Num(sym)]^2 for sym in x_sym])
        d0 = SimpleMvNormal(static ? x0 : Vector(x0), static ? SMatrix{nx,nx}(R_mat) : R_mat)
    else
        R_mat = σ0^2*I(nx)
        d0 = SimpleMvNormal(static ? x0 : Vector(x0), static ? SMatrix{nx,nx}(R_mat) : Matrix(R_mat))
    end

    names = SignalNames(x = string.(x_sym), u = string.(inputs), y = string.(outputs), name = string(nameof(model)))

    # build functions
    force_SA = static
    expression=Val{false}
    t = ModelingToolkit.get_iv(iosys)
    # A function (x, u, p, t) that evaluates the matrix M. The parameter object is of type MTKParameters if split = true
    build(M) = isempty(M) ? Returns(static ? zeros(SMatrix{size(M)...}) : zeros(size(M))) : split ? generate_function(iosys, M, (x_sym,), inputs, ps, t; static) : Symbolics.build_function(M, x_sym, inputs, ps, t; force_SA, expression)[1]
    Afun = build(A)
    Bfun = build(B)
    # Build a function that returns the augmented continuous-time matrix [A B; 0 0]
    # numerically; the matrix exponential is then taken at runtime on the numeric matrix.
    # (Calling Base.exp on a Matrix{Num} dispatches to LinearAlgebra's matrix exponential,
    # which only supports Float/Complex element types.)
    # Only build this when discretization is requested -- the symbolic build is wasted
    # work otherwise and can be slow for non-trivial systems.
    if discretize
        ABaugfun = build(Num.([A B; zeros(nu, nx+nu)]))
        discABfun = (x,u,p,t) -> Base.exp(Ts * ABaugfun(x,u,p,t))
    end

    if parametricA
        if discretize
            A = function (x,u,p,t)
                ABd = (discABfun(x,u,p,t))
                ABd[1:nx, 1:nx]
            end
        else
            A = Afun
        end
    else
        A = really_unwrap.(A)
    end
    if parametricB
        if discretize
            B = function (x,u,p,t)
                ABd = (discABfun(x,u,p,t))
                ABd[1:nx, nx+1:end]
            end
        else
            B = Bfun
        end
    else
        B = really_unwrap.(B)
    end
    if parametricC
        Cfun = build(C)
        C = Cfun
    else
        C = really_unwrap.(C)
    end
    if parametricD
        Dfun = build(D)
        D = Dfun
    else
        D = really_unwrap.(D)
    end
    Rw = R1 # The covariance matrix of the disturbance inputs
    if parametricR1
        Bwfun = build(Bw)
        R1 = function (x,u,p,t)
            Bwi = Bwfun(x,u,p,t)
            Bwi * Rw * Bwi'
        end
    else
        Bw = really_unwrap.(Bw)
        R1 = Bw * Rw * Bw'
    end
    if parametricR2
        Dwfun = build(Dw)
        R2 = let R2=R2
            function (x,u,p,t)
                Dwi = Dwfun(x,u,p,t)
                R2 + Dwi * Rw * Dwi'
            end
        end
    else
        Dw = really_unwrap.(Dw)
        if !iszero(Dw)
            R2 = R2 + Dw * Rw * Dw'
        end
    end

    prob = StateEstimationProblem(model, inputs, outputs; disturbance_inputs, discretization = (f_cont, Ts, x_inds, a_inds, nu)->f_cont, Ts, df = SimpleMvNormal(zeros(nw), I(nw)), dg = SimpleMvNormal(zeros(ny), I(ny)), x0map, pmap, σ0, init, static, split, simplify, force_SA, warn_initialize_determined, kwargs...)

    (; kf=KalmanFilter(A, B, C, D, R1, R2, d0; Ts, nu, ny, nx, p, names), x_sym, ps, iosys, mats, prob)


end
    

include("partially_linear.jl")

end
