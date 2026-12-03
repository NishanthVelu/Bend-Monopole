
"""Port-coupling interface for the surface-strip EFIE solver.

Important:
- This module does not derive the physical port-testing functional.
- Coupling coefficients must come from a specified, compatible
  source and testing formulation.
- The returned vector is not a validated EFIE RHS until those
  coefficients have been physically and mathematically derived.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physics.strip_rwg_basis import RWGBasis
from physics.strip_source_field import GapSourceField


@dataclass(frozen=True)
class PortCouplingResult:
    """Candidate discrete port excitation and its provenance."""

    excitation_vector: np.ndarray
    source_voltage_v: complex
    number_of_basis_functions: int
    coupling_coefficients: np.ndarray
    formulation: str
    model_status: str


def build_port_excitation_vector(
    basis: RWGBasis,
    source: GapSourceField,
    coupling_coefficients: np.ndarray,
    *,
    formulation: str,
) -> PortCouplingResult:
    """Apply explicitly supplied port-coupling coefficients.

    Parameters
    ----------
    basis:
        RWG basis used by the eventual EFIE discretization.
    source:
        Prescribed voltage-gap source model.
    coupling_coefficients:
        One complex coefficient per RWG function. These must be
        derived independently from the chosen port/testing formulation;
        they are not inferred from feed-edge lengths.
    formulation:
        Non-empty description identifying the derivation of the
        coefficients. A label alone does not validate that derivation.

    Returns
    -------
    PortCouplingResult
        Candidate vector equal to source_voltage_v times the supplied
        coupling coefficients. Its physical validity remains unverified.
    """
    if not hasattr(basis, "functions"):
        raise TypeError("basis must provide a functions collection.")

    n_basis = len(basis.functions)
    if n_basis == 0:
        raise ValueError("RWG basis must contain at least one function.")

    voltage = complex(source.source_voltage_v)
    if not np.isfinite(voltage.real) or not np.isfinite(voltage.imag):
        raise ValueError("Source voltage must be finite.")

    coefficients = np.asarray(
        coupling_coefficients,
        dtype=np.complex128,
    )

    if coefficients.ndim != 1:
        raise ValueError("Coupling coefficients must be a 1D array.")

    if coefficients.size != n_basis:
        raise ValueError(
            f"Expected {n_basis} coupling coefficients, "
            f"received {coefficients.size}."
        )

    if not (
        np.all(np.isfinite(coefficients.real))
        and np.all(np.isfinite(coefficients.imag))
    ):
        raise ValueError("Coupling coefficients must be finite.")

    if not isinstance(formulation, str) or not formulation.strip():
        raise ValueError("formulation must be a non-empty description.")

    coefficients = coefficients.copy()
    excitation = voltage * coefficients

    # Make returned arrays read-only to protect result consistency.
    coefficients.setflags(write=False)
    excitation.setflags(write=False)

    return PortCouplingResult(
        excitation_vector=excitation,
        source_voltage_v=voltage,
        number_of_basis_functions=n_basis,
        coupling_coefficients=coefficients,
        formulation=formulation.strip(),
        model_status=(
            "CANDIDATE_PORT_VECTOR_PHYSICAL_COUPLING_NOT_VALIDATED"
        ),
    )
