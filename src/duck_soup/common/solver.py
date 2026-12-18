# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Gives QUACS column functions access to the state of a MICM solver, and lets them
solve it.

The solver is a `musica.MICM`, built and configured with the musica package: with any
mechanism, solver type and solver parameters, and with or without an aerosol model.
`MicmColumn` makes a state of the solver for one column, and provides each of its
variables as a QUACS local variable. A function passed to `for_each_column` fills them
from the variables of the host application, solves, and reads the results back.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import musica
from quacs import LocalMemory, LocalVariable

try:
    from musica.micm import SolverState, solve_status_function
except ImportError as error:
    raise ImportError(
        f"musica {musica.__version__} does not have the views of the state of a solver "
        f"and the solve function that duck_soup uses. Install a newer musica."
    ) from error

# What `MicmColumn.solve` returns for a solve that converged
CONVERGED = int(SolverState.Converged)


def status_name(status: int) -> str:
    """The name that MICM gives to a value that `MicmColumn.solve` returns."""
    if status < 0:
        return "the solve could not be run"
    return str(SolverState(status).name)


def _in_order(ordering: dict[str, int]) -> tuple[str, ...]:
    """The names of an ordering of MICM, by their position in the state of the solver."""
    return tuple(sorted(ordering, key=ordering.__getitem__))


def species_names(solver: Any) -> tuple[str, ...]:
    """The names of the species of a solver, in the order that MICM holds them."""
    return _in_order(solver.create_state(1).get_species_ordering())


def rate_parameter_names(solver: Any) -> tuple[str, ...]:
    """The names of the user-defined rate parameters of a solver, in the order that
    MICM holds them."""
    return _in_order(solver.create_state(1).get_user_defined_rate_parameters_ordering())


class MicmColumn:
    """A state of a MICM solver for one column of `nlevels` grid cells.

    `solver` is a `musica.MICM`.

    A function passed to `for_each_column()` can use a `MicmColumn` to solve chemistry
    by:
    - filling the local variables with current state data
    - calling `solve()`
    - and reading back the updated species concentrations

    `species`: the concentration of each species [mol m-3], by name
    `rate_parameters`: user-defined rate parameters by name
    environmental data: `temperature` [K], `pressure` [Pa], and `air_density` [mol m-3]
    `solve(time_step)`: advances the chemical system by `time_step` seconds, and returns
                        `CONVERGED` or the state that MICM ended the solve in, which
                        `status_name` gives the name of

    Each of these is passed to `for_each_column()` as an argument, or used by the
    function that is passed. `state` is the `musica.micm.State` that they refer to.

    The local variables and `solve` can be used for as long as the `MicmColumn`
    exists.
    """

    def __init__(self, solver: Any, nlevels: int) -> None:
        if not isinstance(solver, musica.MICM):
            raise TypeError(f"A MICM column needs a musica.MICM, not {solver!r}.")
        if solver.solver_type() == musica.SolverType.cuda_rosenbrock:
            raise ValueError("CUDA solvers are not supported yet.")
        self._solver = solver
        self.state = state = solver.create_state(nlevels)

        # Level `k` of variable `i` is at `[k // block_size, i, k % block_size]`.
        concentrations = state.get_concentrations_view()
        parameters = state.get_user_defined_rate_parameters_view()
        conditions = state.get_conditions_view()

        # MICM can move the concentrations in a solve. The solve stores their address
        # where QUACS looks for it.
        self._concentrations = LocalMemory(concentrations)
        self.species = {
            name: LocalVariable(concentrations[:, i, :], self._concentrations)
            for i, name in enumerate(_in_order(state.get_species_ordering()))
        }
        self.rate_parameters = {
            name: LocalVariable(parameters[:, i, :])
            for i, name in enumerate(
                _in_order(state.get_user_defined_rate_parameters_ordering())
            )
        }
        self.temperature = LocalVariable(conditions["temperature"])
        self.pressure = LocalVariable(conditions["pressure"])
        self.air_density = LocalVariable(conditions["air_density"])
        self.solve = _solve(
            solver.address, state.address, self._concentrations.slot_address
        )


def _solve(solver: int, state: int, concentrations: int) -> Callable[[float], int]:
    """The function that solves a state. Every argument is an address."""
    solve_status = solve_status_function()

    def solve(time_step: float) -> int:
        status: int = solve_status(solver, state, time_step, concentrations)
        return status

    return solve
