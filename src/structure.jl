# Copyright (c) 2026: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

"""
    Stage() <: MOI.AbstractVariableAttribute

The stage of a variable in the optimal control problem. The value is an
`Integer`, the stages of the problem are the distinct values of this attribute,
sorted in increasing order.

The variables of a stage are not explicitly classified into states and
controls. Instead, an equality constraint involving variables of two
consecutive stages `k` and `k + 1` is detected as a dynamics constraint
`x[k+1][i] = f(u[k], x[k])`. For this, it must involve exactly one variable of
stage `k + 1`, which must appear affinely. The variables of stage `k + 1`
defined by such constraints are its states. All other variables are controls.

All other constraints, as well as the Hessian of the objective, must only
involve variables of a single stage.

If this attribute is not set for any variable, all the variables are in the
same stage so any nonlinear program can be solved but no structure is
exploited.
"""
struct Stage <: MOI.AbstractVariableAttribute end

@enum(_ConstraintKind, _PATH, _DYNAMICS, _INEQUALITY)

const _SCALAR_SETS = Union{
    MOI.EqualTo{Float64},
    MOI.GreaterThan{Float64},
    MOI.LessThan{Float64},
    MOI.Interval{Float64},
}

# A row of Fatrop's equality constraints. Its residual is
# `scale * (g[row] - constant)` where `g` is the vector of the rows of the
# evaluator followed by the bounded variables.
struct _Row
    row::Int
    kind::_ConstraintKind
    # 1-based stage of the constraint. For dynamics, it is the stage `k` of
    # `x[k+1] = f(u[k], x[k])`.
    stage::Int
    # 1-based index of the constraint in its block of the stage
    index::Int
    scale::Float64
    constant::Float64
    lower::Float64
    upper::Float64
end

_add_variables!(vars, f::MOI.VariableIndex) = push!(vars, f)
_add_variables!(_, ::Real) = nothing

function _add_variables!(vars, f::MOI.ScalarAffineFunction)
    for term in f.terms
        push!(vars, term.variable)
    end
    return
end

function _add_variables!(vars, f::MOI.ScalarQuadraticFunction)
    for term in f.quadratic_terms
        push!(vars, term.variable_1)
        push!(vars, term.variable_2)
    end
    for term in f.affine_terms
        push!(vars, term.variable)
    end
    return
end

function _add_variables!(vars, f::MOI.ScalarNonlinearFunction)
    for arg in f.args
        _add_variables!(vars, arg)
    end
    return
end

function _contains(f, y::MOI.VariableIndex)
    vars = Set{MOI.VariableIndex}()
    _add_variables!(vars, f)
    return y in vars
end

# Return the coefficient `a` such that `f(x) = a * y + h(x)` where `h` does not
# depend on `y`. Return `nothing` if `f` is not affine in `y` or if this is not
# apparent from the expression tree.
_linear_coefficient(::Any, _) = nothing
_linear_coefficient(f::MOI.VariableIndex, y) = f == y ? 1.0 : 0.0
_linear_coefficient(::Real, _) = 0.0

function _linear_coefficient(f::MOI.ScalarAffineFunction, y)
    return sum(t.coefficient for t in f.terms if t.variable == y; init = 0.0)
end

function _linear_coefficient(f::MOI.ScalarQuadraticFunction, y)
    for term in f.quadratic_terms
        if term.variable_1 == y || term.variable_2 == y
            return
        end
    end
    return sum(
        t.coefficient for t in f.affine_terms if t.variable == y;
        init = 0.0,
    )
end

function _linear_coefficient(f::MOI.ScalarNonlinearFunction, y)
    if !_contains(f, y)
        return 0.0
    end
    coefs = [_linear_coefficient(arg, y) for arg in f.args]
    if any(isnothing, coefs)
        return
    end
    if f.head == :+
        return sum(coefs)
    elseif f.head == :-
        if length(coefs) == 1
            return -coefs[1]
        end
        return coefs[1] - sum(coefs[2:end])
    elseif f.head == :*
        # `y` is multiplied by constants only
        if count(!iszero, coefs) == 1 &&
           count(arg -> !(arg isa Real), f.args) == 1
            return prod(arg for arg in f.args if arg isa Real; init = 1.0) *
                   sum(coefs)
        end
    end
    return
end

function _stages(stage::Dict{MOI.VariableIndex,Any}, vars)
    if isempty(stage)
        return ones(Int, length(vars)), 1
    end
    for vi in vars
        if !haskey(stage, vi)
            error(
                "The `Fatrop.Stage` attribute is set for some variables but " *
                "not for the variable $vi.",
            )
        end
    end
    sorted = sort!(unique(stage[vi] for vi in vars))
    position = Dict(value => k for (k, value) in enumerate(sorted))
    return Int[position[stage[vi]] for vi in vars], length(sorted)
end

"""
    struct _OCP

Optimal control problem structure detected from the MOI model together with an
evaluator of its derivatives.

The bounds of the variables are not rows of the evaluator so they are added as
additional rows: the rows of `g` are the rows of the evaluator followed by the
variables of `bounded`.
"""
struct _OCP
    K::Int
    nu::Vector{Int}
    nx::Vector{Int}
    ng::Vector{Int}
    ng_ineq::Vector{Int}
    # `variables[i]` is the variable at index `i` of Fatrop's primal vector
    variables::Vector{MOI.VariableIndex}
    # `position[j]` is the index in Fatrop's primal vector of the column `j` of
    # the evaluator
    position::Vector{Int}
    # `offsets[k]` is the offset of `u[k]` in Fatrop's primal vector
    offsets::Vector{Int}
    # The stage of each entry of Fatrop's primal vector
    variable_stage::Vector{Int}
    # Fatrop's equality constraints: the path equality constraints of all
    # stages, then the dynamics, then the inequality constraints.
    rows::Vector{_Row}
    # `rows[ineq_offsets[k] + i]` is the `i`th inequality constraint of stage
    # `k`
    ineq_offsets::Vector{Int}
    # `rows[row_of[r]].row == r` and `row_of[r]` is `0` if the row `r` of `g`
    # is not given to Fatrop
    row_of::Vector{Int}
    # Columns of the evaluator whose variable is bounded
    bounded::Vector{Int}
    # `g[bound_row[j]]` is the column `j`, `0` if it is not bounded
    bound_row::Vector{Int}
    evaluator::MOI.AbstractNLPEvaluator
    jacobian_structure::Vector{Tuple{Int,Int}}
    hessian_structure::Vector{Tuple{Int,Int}}
    # Buffers
    x::Vector{Float64}
    gradient::Vector{Float64}
    g::Vector{Float64}
    jacobian::Vector{Float64}
    hessian::Vector{Float64}
    multipliers::Vector{Float64}
    # One dense matrix per stage, they are packed in Fatrop's matrices
    RSQ::Vector{Matrix{Float64}}
    BA::Vector{Matrix{Float64}}
    Gg::Vector{Matrix{Float64}}
    Gg_ineq::Vector{Matrix{Float64}}
end

function _OCP(
    model::MOI.ModelLike,
    backend::MOI.Nonlinear.AbstractAutomaticDifferentiation,
    stage::Dict{MOI.VariableIndex,Any},
    equality_functions::Dict{MOI.ConstraintIndex,MOI.AbstractScalarFunction},
)
    columns = MOI.get(model, MOI.ListOfVariableIndices())
    column_stage, K = _stages(stage, columns)
    evaluator = MOI.Nonlinear.Evaluator(model, backend, columns)
    if !(:Hess in MOI.features_available(evaluator))
        error(
            "Fatrop requires the Hessian of the Lagrangian. Provide the " *
            "Hessian of multivariate user-defined operators.",
        )
    end
    MOI.initialize(evaluator, [:Grad, :Jac, :Hess])
    jacobian_structure = MOI.jacobian_structure(evaluator)
    hessian_structure = MOI.hessian_lagrangian_structure(evaluator)
    bounds = MOI.Utilities.constraint_bounds(model)
    variable_bounds = MOI.Utilities.variable_bounds(model)
    m = length(bounds.lower)
    bounded = [
        j for
        j in eachindex(columns) if isfinite(variable_bounds.lower[j]) ||
            isfinite(variable_bounds.upper[j])
    ]
    bound_row = zeros(Int, length(columns))
    bound_row[bounded] = m .+ eachindex(bounded)
    lower = [bounds.lower; variable_bounds.lower[bounded]]
    upper = [bounds.upper; variable_bounds.upper[bounded]]
    row_columns = [Int[] for _ in eachindex(lower)]
    for (r, j) in jacobian_structure
        push!(row_columns[r], j)
    end
    for j in bounded
        push!(row_columns[bound_row[j]], j)
    end
    foreach(unique!, row_columns)
    # The constraint of each row of the evaluator, its function is needed to
    # find the coefficient of the next state in the dynamics
    row_ci = Vector{MOI.ConstraintIndex}(undef, m)
    for (F, S) in MOI.get(model, MOI.ListOfConstraintTypesPresent())
        if F != MOI.VariableIndex
            for ci in MOI.get(model, MOI.ListOfConstraintIndices{F,S}())
                row_ci[MOI.Utilities.rows(model, ci)] = ci
            end
        end
    end
    g = zeros(length(lower))
    MOI.eval_constraint(evaluator, view(g, 1:m), zeros(length(columns)))
    path = [_Row[] for _ in 1:K]
    ineq = [_Row[] for _ in 1:K]
    # `dynamics[k]` defines the states of stage `k`
    dynamics = [Pair{Int,_Row}[] for _ in 1:K]
    for r in eachindex(lower)
        L, U = lower[r], upper[r]
        is_equality = L == U
        # Fatrop fails on an inequality constraint with infinite lower and
        # upper bounds and on an equality constraint with a zero Jacobian so we
        # do not give these constraints to Fatrop.
        if !is_equality && isinf(L) && isinf(U)
            continue
        end
        if isempty(row_columns[r]) && L <= g[r] <= U
            continue
        end
        # A constraint that is constant but not satisfied is kept in the first
        # stage, Fatrop will report the problem as infeasible.
        stages = sort!(unique(column_stage[row_columns[r]]))
        k = isempty(stages) ? 1 : first(stages)
        if length(stages) <= 1
            if is_equality
                push!(path[k], _Row(r, _PATH, k, 0, 1.0, L, NaN, NaN))
            else
                push!(ineq[k], _Row(r, _INEQUALITY, k, 0, 1.0, 0.0, L, U))
            end
            continue
        end
        ci = row_ci[r]
        next = [j for j in row_columns[r] if column_stage[j] == k + 1]
        if length(stages) != 2 ||
           stages[2] != k + 1 ||
           !is_equality ||
           length(next) != 1
            error(
                "The constraint $ci involves variables of the stages " *
                "$stages. A constraint involving several stages must be " *
                "an equality constraint involving the variables of two " *
                "consecutive stages `k` and `k + 1` with exactly one " *
                "variable of stage `k + 1`.",
            )
        end
        y = columns[only(next)]
        a = _linear_coefficient(equality_functions[ci], y)
        if isnothing(a) || iszero(a)
            error(
                "The dynamics constraint $ci is not affine in the " *
                "variable $y of the next stage.",
            )
        end
        # `x[k+1] = f(u[k], x[k])` is `0 = a * y + h(x) - c` so Fatrop's
        # residual `f(u[k], x[k]) - x[k+1]` is `-(a * y + h(x) - c) / a`.
        push!(
            dynamics[k+1],
            only(next) => _Row(r, _DYNAMICS, k, 0, -1 / a, L, NaN, NaN),
        )
    end
    variables = MOI.VariableIndex[]
    position = zeros(Int, length(columns))
    offsets = zeros(Int, K)
    nu = zeros(Int, K)
    nx = zeros(Int, K)
    for k in 1:K
        states = first.(dynamics[k])
        if !allunique(states)
            error(
                "Several dynamics constraints define the same state of stage $k.",
            )
        end
        offsets[k] = length(variables)
        state_set = Set(states)
        for j in eachindex(columns)
            if column_stage[j] == k && !(j in state_set)
                push!(variables, columns[j])
                position[j] = length(variables)
            end
        end
        nu[k] = length(variables) - offsets[k]
        for j in states
            push!(variables, columns[j])
            position[j] = length(variables)
        end
        nx[k] = length(states)
    end
    rows = _Row[]
    function add_rows(block)
        for (i, row) in enumerate(block)
            push!(
                rows,
                _Row(
                    row.row,
                    row.kind,
                    row.stage,
                    i,
                    row.scale,
                    row.constant,
                    row.lower,
                    row.upper,
                ),
            )
        end
        return
    end
    for k in 1:K
        add_rows(path[k])
    end
    for k in 2:K
        add_rows(last.(dynamics[k]))
    end
    ineq_offsets = zeros(Int, K)
    for k in 1:K
        ineq_offsets[k] = length(rows)
        add_rows(ineq[k])
    end
    row_of = zeros(Int, length(lower))
    for (i, row) in enumerate(rows)
        row_of[row.row] = i
    end
    variable_stage = zeros(Int, length(variables))
    variable_stage[position] = column_stage
    for (i, j) in hessian_structure
        if column_stage[i] != column_stage[j]
            error(
                "The Hessian of the Lagrangian has a nonzero between the " *
                "variable $(columns[i]) of stage $(column_stage[i]) and " *
                "the variable $(columns[j]) of stage $(column_stage[j]). " *
                "Only the dynamics constraints may couple different stages.",
            )
        end
    end
    n = nu .+ nx
    return _OCP(
        K,
        nu,
        nx,
        [length(path[k]) for k in 1:K],
        [length(ineq[k]) for k in 1:K],
        variables,
        position,
        offsets,
        variable_stage,
        rows,
        ineq_offsets,
        row_of,
        bounded,
        bound_row,
        evaluator,
        jacobian_structure,
        hessian_structure,
        zeros(length(columns)),
        zeros(length(columns)),
        g,
        zeros(length(jacobian_structure)),
        zeros(length(hessian_structure)),
        zeros(m),
        [zeros(n[k], n[k]) for k in 1:K],
        [zeros(n[k], k < K ? nx[k+1] : 0) for k in 1:K],
        [zeros(n[k], length(path[k])) for k in 1:K],
        [zeros(n[k], length(ineq[k])) for k in 1:K],
    )
end

# Position of the variable at index `i` of Fatrop's primal vector in
# `[u[k]; x[k]]`
_local(ocp::_OCP, i) = i - ocp.offsets[ocp.variable_stage[i]]

# Set `ocp.x` to Fatrop's primal vector `primal` in the order of the columns of
# the evaluator
function _set_x!(ocp::_OCP, primal)
    for (j, i) in enumerate(ocp.position)
        ocp.x[j] = primal[i]
    end
    return ocp.x
end

# The evaluator applies the objective sense so this is the objective to minimize
function _eval_objective(ocp::_OCP, primal)
    return MOI.eval_objective(ocp.evaluator, _set_x!(ocp, primal))
end

function _eval_objective_gradient(ocp::_OCP, grad, primal)
    MOI.eval_objective_gradient(
        ocp.evaluator,
        ocp.gradient,
        _set_x!(ocp, primal),
    )
    for (j, i) in enumerate(ocp.position)
        grad[i] = ocp.gradient[j]
    end
    return
end

# Set `ocp.g` to the rows of the evaluator and the bounded variables
function _eval_g!(ocp::_OCP, primal)
    x = _set_x!(ocp, primal)
    m = length(ocp.multipliers)
    MOI.eval_constraint(ocp.evaluator, view(ocp.g, 1:m), x)
    for (b, j) in enumerate(ocp.bounded)
        ocp.g[m+b] = x[j]
    end
    return ocp.g
end

function _eval_constraint_violation(ocp::_OCP, res, primal)
    g = _eval_g!(ocp, primal)
    for (r, row) in enumerate(ocp.rows)
        res[r] = row.scale * (g[row.row] - row.constant)
    end
    return
end

function _add_jacobian_entry(ocp::_OCP, r, j, value)
    if iszero(ocp.row_of[r])
        return
    end
    row = ocp.rows[ocp.row_of[r]]
    i = ocp.position[j]
    k = row.stage
    if ocp.variable_stage[i] != k
        # This is the state of stage `k + 1` defined by the dynamics, Fatrop
        # assumes its coefficient is `-1`.
        return
    end
    if row.kind == _PATH
        A = ocp.Gg[k]
    elseif row.kind == _DYNAMICS
        A = ocp.BA[k]
    else
        A = ocp.Gg_ineq[k]
    end
    # Fatrop's matrices are transposed: one column per constraint
    A[_local(ocp, i), row.index] += row.scale * value
    return
end

function _eval_constraint_jacobian(ocp::_OCP, primal)
    x = _set_x!(ocp, primal)
    MOI.eval_constraint_jacobian(ocp.evaluator, ocp.jacobian, x)
    for k in 1:ocp.K
        fill!(ocp.BA[k], 0.0)
        fill!(ocp.Gg[k], 0.0)
        fill!(ocp.Gg_ineq[k], 0.0)
    end
    for ((r, j), value) in zip(ocp.jacobian_structure, ocp.jacobian)
        _add_jacobian_entry(ocp, r, j, value)
    end
    for j in ocp.bounded
        _add_jacobian_entry(ocp, ocp.bound_row[j], j, 1.0)
    end
    return
end

function _eval_hessian_lagrangian(ocp::_OCP, primal, objective_scale, λ)
    m = length(ocp.multipliers)
    fill!(ocp.multipliers, 0.0)
    for (r, row) in enumerate(ocp.rows)
        if row.row <= m
            ocp.multipliers[row.row] = row.scale * λ[r]
        end
    end
    MOI.eval_hessian_lagrangian(
        ocp.evaluator,
        ocp.hessian,
        _set_x!(ocp, primal),
        objective_scale,
        ocp.multipliers,
    )
    for k in 1:ocp.K
        fill!(ocp.RSQ[k], 0.0)
    end
    for ((i, j), value) in zip(ocp.hessian_structure, ocp.hessian)
        i, j = ocp.position[i], ocp.position[j]
        H = ocp.RSQ[ocp.variable_stage[i]]
        li, lj = _local(ocp, i), _local(ocp, j)
        H[li, lj] += value
        if li != lj
            H[lj, li] += value
        end
    end
    return
end
