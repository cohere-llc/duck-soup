# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""A parameterization that solves chemistry with MICM."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import Any, Literal

import musica
import numpy as np
from musica.mechanism_configuration import Species as MicmSpecies
from quacs import LocalVariable, QuacsState, VariableSpec
from quacs.accessors import Argument
from quacs.shapes import GridShape
from quacs.variables import (
    Definition,
    Permissions,
    VariableDefinition,
    is_definition,
)

from duck_soup.common.aerosol import AerosolState
from duck_soup.common.solver import (
    CONVERGED,
    MicmColumn,
    rate_parameter_names,
    species_names,
    status_name,
)


class MicmSolveError(RuntimeError):
    """MICM did not converge for one or more columns."""


class _ColumnFunction:
    """Builds the function that `MicmChemistry` passes to `for_each_column`.

    The function is written as source text, with one line per transfered value.

    `parameters`: names of the function's arguments
    `arguments`: what gets passed to `for_each_column`
    `namespace`: names of functions and constants called in the function
    """

    def __init__(self) -> None:
        self.parameters: list[str] = []
        self.arguments: list[Argument] = []
        self.namespace: dict[str, Any] = {}
        self._host_variables: dict[str, str] = {}

    def host(self, definition: Definition | VariableSpec) -> str:
        """The name of the argument for a host variable."""
        if definition.name not in self._host_variables:
            self._host_variables[definition.name] = self._argument(
                "host", definition.name
            )
        return self._host_variables[definition.name]

    def micm(self, local: LocalVariable) -> str:
        """The name of the argument for part of MICM's memory."""
        return self._argument("micm", local)

    def value(self, definition: Definition) -> str:
        """The text that gives the value of a variable for a grid cell."""
        # A variable with one value for the whole domain is passed as a number.
        suffix = "" if definition.shape is GridShape.DOMAIN else ".get()"
        return self.host(definition) + suffix

    def build(
        self,
        copy_in: list[str],
        copy_out: list[str],
        solve: Callable[[float], int],
        tally: _Tally,
    ) -> Any:
        """Returns the function for the lines that copy a grid cell in and out.

        The function counts the columns that it solves in `tally`.
        """
        self.namespace["solve"] = solve
        solves = self._argument("solves", tally.solves)
        failures = self._argument("failures", tally.failures)
        first_status = self._argument("first_status", tally.first_status)
        lines = [
            f"def micm_column(column, {', '.join(self.parameters)}, time_step):",
            "    while True:",
            *(f"        {line}" for line in copy_in),
            "        if column.at_model_top():",
            "            break",
            "        column.step_toward_model_top()",
            "    status = solve(time_step)",
            f"    {solves}.set({solves}.get() + 1)",
            f"    if status != {CONVERGED}:",
            f"        if {failures}.get() == 0:",
            f"            {first_status}.set(status)",
            f"        {failures}.set({failures}.get() + 1)",
        ]
        if copy_out:
            # A column that does not converge is left as it was.
            lines += [
                "    else:",
                "        while True:",
                *(f"            {line}" for line in copy_out),
                "            if column.at_surface():",
                "                break",
                "            column.step_toward_surface()",
            ]
        exec("\n".join(lines) + "\n", self.namespace)  # noqa: S102
        return self.namespace["micm_column"]

    def _argument(self, kind: str, argument: Argument) -> str:
        name = f"{kind}_{len(self.parameters)}"
        self.parameters.append(name)
        self.arguments.append(argument)
        return name


class _Tally:
    """Counts of the columns that an operation solves, kept where the function that
    solves a column can add to them.

    The function is applied to one column at a time, and adds to the counts at
    whichever level it has selected, so a count is the total over the levels.
    """

    def __init__(self, nlevels: int) -> None:
        self._counts = np.zeros((3, nlevels), dtype=np.int64)
        self.solves = LocalVariable(self._counts[0])
        self.failures = LocalVariable(self._counts[1])
        # The state that MICM ended the first solve that did not converge in
        self.first_status = LocalVariable(self._counts[2])

    def report(self) -> tuple[int, int, int]:
        """Returns the number of solves, the number that did not converge, and the
        state that MICM ended the first of those in. Starts the counts again."""
        solves, failures, first_status = (
            int(count) for count in self._counts.sum(axis=1)
        )
        self._counts[...] = 0
        return solves, failures, first_status


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_names(
    kind: str, given: Mapping[str, Any], expected: tuple[str, ...]
) -> None:
    """Checks that something is given for every species or rate parameter of a mechanism."""
    missing = [name for name in expected if name not in given]
    unknown = [name for name in given if name not in expected]
    if missing or unknown:
        problems = []
        if missing:
            problems.append(f"nothing is given for {missing}")
        if unknown:
            problems.append(f"the mechanism has no {unknown}")
        raise ValueError(
            f"`{kind}` must have one entry for each of the mechanism's {expected}: "
            f"{' and '.join(problems)}."
        )


def _check_input(role: str, definition: Any) -> None:
    """Checks that a variable can give a value for every grid cell of a column."""
    if not is_definition(definition):
        raise TypeError(f"{role} must be a VariableDefinition, not {definition!r}.")
    if (
        definition.shape is GridShape.INTERFACE
        or definition.dtype != "float"
        or definition.extra_dimension is not None
    ):
        raise ValueError(
            f"{role} cannot be variable '{definition.name}': it must be a float variable, "
            f"and cannot have one value per interface or an extra dimension."
        )


def _check_aerosol(aerosol: AerosolState | None) -> None:
    """Checks that the aerosol of a mechanism can be used."""
    if aerosol is None:
        return
    if not isinstance(aerosol, AerosolState):
        raise TypeError(f"`aerosol` must be an AerosolState, not {aerosol!r}.")
    described = aerosol.mechanism.aerosol
    if len(described.processes) > 0 or len(described.constraints) > 0:
        raise ValueError(
            "The mechanism has aerosol processes or constraints. They need the MIAM aerosol "
            "model, which is not supported yet, so they would not be solved."
        )


# The properties of a MICM species that the definition of a variable can set.
_SPECIES_PROPERTIES = ("absolute_tolerance", "is_third_body", "molecular_weight_kg_mol")


def _defined_properties(definition: Definition | None) -> dict[str, Any]:
    """The properties of a MICM species that a variable definition sets."""
    properties: dict[str, Any] = {}
    if definition is None:
        return properties
    for cls in definition.__mro__:
        if not issubclass(cls, VariableDefinition):
            continue
        for name in _SPECIES_PROPERTIES:
            if name in vars(cls):
                properties.setdefault(name, vars(cls)[name])
    return properties


def host_species(variable: VariableSpec) -> MicmSpecies:
    """Returns a MICM species usable in mechanism definitions from a QUACS variable specification.

    The species has the name of the variable, and the `absolute_tolerance`,
    `is_third_body` and `molecular_weight_kg_mol` that the definition of the variable
    sets. A property that the definition does not set is left as MICM has it.

    A third-body species is not a species of the solver: MICM takes its amount from
    `air_density`. Do not give `MicmChemistry` a variable for it.
    """
    return MicmSpecies(name=variable.name, **_defined_properties(variable.definition))


class MicmChemistry:
    """Chemistry solved by MICM, with one solve per column.

    `solver` is a `musica.MICM`, built and configured with the musica package: with any
    mechanism, solver type and solver parameters.

    `species` gives a variable for each species of the solver, by the name of the
    species. Any species included in mechanism that inherits from `PerCell[float]` is registered with
    the host-model as "owned" by the MICM chemistry parameterization. Inheritence from shapes
    and types other than `PerCell[float]` is not allowed.

    The variable permissions are used to determine how MICM interacts with them:
    - `variable.update()`: chemistry advances a pre-existing variable
    - `variable.own()`: chemistry advances a variable created by the host application for MICM
    - `variable.read_only()`: chemistry starts from the variable's value, but does not overwrite it
                             with the results

    Variables owned by MICM still need to be separately initialized.

    `rate_parameters` gives a variable or constant for each user-defined rate parameter in the
    mechanism by name (e.g., `"PHOTO.jo2"`).

    `temperature` [K], `pressure` [Pa], and `air_density` [mol m-3] are variables.
    `time_step` [s] is a variable with one value for the whole domain, or a number.

    The variable of a species is its concentration [mol m-3]. A host application that
    holds a species in another form, such as a mixing ratio, gives a `Mapped` for the
    variable in its `mapping`.

    `aerosol` is the state of the aerosol of the mechanism, for a mechanism with
    aerosol representations. The chemistry owns its variables, so the host
    application creates them, and parameterizations add to them and read from them.
    MICM does not change them: aerosol processes and constraints, which the MIAM
    aerosol model solves, are not supported yet.

    `on_failure` specifies what happens on a convergence failure:
    - `"error"`: raises `MicmSolveError`
    - `"warn"`: issues a `RuntimeWarning`

    On any convergence failure, species amounts are left at their initial values.

    `name` is the name to use in the hook configurations.
    """

    def __init__(
        self,
        solver: Any,
        *,
        species: Mapping[str, VariableSpec],
        temperature: Definition,
        pressure: Definition,
        air_density: Definition,
        time_step: Definition | float,
        rate_parameters: Mapping[str, Definition | float] | None = None,
        aerosol: AerosolState | None = None,
        on_failure: Literal["error", "warn"] = "error",
        name: str = "micm",
    ) -> None:
        if not isinstance(solver, musica.MICM):
            raise TypeError(
                f"The chemistry needs a solver that was built with `musica.MICM()`, not "
                f"{solver!r}."
            )
        if on_failure not in ("error", "warn"):
            raise ValueError(
                f"`on_failure` must be 'error' or 'warn', not {on_failure!r}."
            )
        self.name = name
        self._on_failure = on_failure
        self._conditions = (temperature, pressure, air_density)
        self._time_step = time_step
        self._rate_parameters = dict(rate_parameters or {})
        self._aerosol = aerosol
        _check_aerosol(aerosol)
        self._column: MicmColumn | None = None
        self._tally: _Tally | None = None
        self._nlevels = 0
        self._function: Callable[..., None] | None = None
        self._arguments: list[Argument] = []
        self._solver = solver
        self._species_names = species_names(solver)
        self._rate_parameter_names = rate_parameter_names(solver)
        # In MICM's order, so that the generated function follows MICM's memory.
        _check_names("species", species or {}, self._species_names)
        self._species = {name: species[name] for name in self._species_names}
        self._check()

    def register_variables(self) -> list[VariableSpec]:
        requests = {
            spec.name: spec for spec in self._species.values() if spec is not None
        }
        inputs: list[Any] = [
            *self._conditions,
            self._time_step,
            *self._rate_parameters.values(),
        ]
        for quantity in inputs:
            if is_definition(quantity):
                requests.setdefault(quantity.name, quantity.read_only())
        if self._aerosol is not None:
            for definition in self._aerosol.variables:
                requests[definition.name] = definition.own()
        return list(requests.values())

    def run(self, state: QuacsState) -> None:
        """Advances the chemistry of every column by one time step."""
        if self._column is None or self._nlevels != state.nlevels:
            self._prepare(state.nlevels)
        assert self._tally is not None
        assert self._function is not None
        state.for_each_column(self._function, *self._arguments)
        solves, failures, first_status = self._tally.report()
        if failures:
            message = (
                f"MICM did not converge for {failures} of {solves} columns in "
                f"'{self.name}'. The first of them ended with: "
                f"{status_name(first_status)}. The species of those columns were left "
                f"as they were."
            )
            if self._on_failure == "error":
                raise MicmSolveError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)

    def _check(self) -> None:
        _check_names(
            "rate_parameters", self._rate_parameters, self._rate_parameter_names
        )
        variables: dict[str, str] = {}
        for name, spec in self._species.items():
            if spec is None:
                continue
            if not isinstance(spec, VariableSpec):
                raise TypeError(
                    f"Species '{name}' needs a variable requested with `update()`, `own()` or "
                    f"`read_only()`, not {spec!r}."
                )
            if (
                spec.shape is not GridShape.CELL
                or spec.dtype != "float"
                or spec.extra_dimension is not None
            ):
                raise ValueError(
                    f"Species '{name}' cannot be variable '{spec.name}': a species needs a "
                    f"float variable with one value per grid cell, and no extra dimension."
                )
            if variables.setdefault(spec.name, name) != name:
                raise ValueError(
                    f"Variable '{spec.name}' is given for two species: '{variables[spec.name]}' "
                    f"and '{name}'."
                )
        for role, definition in zip(
            ("temperature", "pressure", "air_density"), self._conditions
        ):
            _check_input(f"`{role}`", definition)
        for name, quantity in self._rate_parameters.items():
            if not _is_number(quantity):
                _check_input(f"Rate parameter '{name}'", quantity)
        if not _is_number(self._time_step) and (
            not is_definition(self._time_step)
            or self._time_step.shape is not GridShape.DOMAIN
            or self._time_step.dtype != "float"
        ):
            raise ValueError(
                f"`time_step` must be a number, or a float variable with one value for the "
                f"whole domain, not {self._time_step!r}."
            )

    def _prepare(self, nlevels: int) -> None:
        """Creates MICM's memory for a column, and the function that solves a column."""
        column = self._column = MicmColumn(self._solver, nlevels)
        tally = self._tally = _Tally(nlevels)
        self._nlevels = nlevels
        function = _ColumnFunction()
        copy_in, copy_out = [], []
        locals_ = (column.temperature, column.pressure, column.air_density)
        for local, definition in zip(locals_, self._conditions):
            copy_in.append(f"{function.micm(local)}.set({function.value(definition)})")
        for name, quantity in self._rate_parameters.items():
            local = column.rate_parameters[name]
            if is_definition(quantity):
                copy_in.append(
                    f"{function.micm(local)}.set({function.value(quantity)})"
                )
            else:
                # MICM does not change a rate parameter, so a constant is set once.
                local.array[...] = quantity
        for name, spec in self._species.items():
            micm = function.micm(column.species[name])
            if spec is None:
                # reset untracked species prior to solving
                copy_in.append(f"{micm}.set(0.0)")
                continue
            host = function.host(spec)
            copy_in.append(f"{micm}.set({host}.get())")
            if spec.permissions is not Permissions.READ_ONLY:
                copy_out.append(f"{host}.set({micm}.get())")
        self._function = function.build(copy_in, copy_out, column.solve, tally)
        time_step = self._time_step
        self._arguments = [
            *function.arguments,
            time_step.name if is_definition(time_step) else float(time_step),
        ]
