
"""Electromagnetic Green-function kernels for a source above an infinite PEC.

Convention:
    Time dependence: exp(+j*w*t)
    Ground plane: z = 0
    Physical source and observation points: z > 0

This module supplies scalar Green functions and image-source kernels.
It does not assemble the EFIE or a MoM impedance matrix.
"""

from dataclasses import dataclass
import numpy as np


# Physical constants in SI units.
C0 = 299_792_458.0
MU0 = 4.0e-7 * np.pi
EPS0 = 1.0 / (MU0 * C0**2)
ETA0 = np.sqrt(MU0 / EPS0)


@dataclass(frozen=True)
class KernelValues:
    """Green-function values for direct and image contributions."""

    direct: complex
    image: complex
    electric_charge_combined: complex


def _validate_frequency(frequency_hz: float) -> float:
    """Validate frequency and return it as a float."""
    frequency = float(frequency_hz)

    if not np.isfinite(frequency) or frequency <= 0.0:
        raise ValueError("frequency_hz must be finite and positive")

    return frequency


def _validate_point(point_m, name: str) -> np.ndarray:
    """Validate a 3D point in metres."""
    point = np.asarray(point_m, dtype=float)

    if point.shape != (3,):
        raise ValueError(f"{name} must contain exactly 3 coordinates")

    if not np.all(np.isfinite(point)):
        raise ValueError(f"{name} contains NaN or infinity")

    if point[2] <= 0.0:
        raise ValueError(
            f"{name} must be strictly above the ground plane z=0"
        )

    return point


def wavenumber(frequency_hz: float) -> float:
    """Return the free-space wavenumber k = omega/c, in rad/m."""
    frequency = _validate_frequency(frequency_hz)
    return 2.0 * np.pi * frequency / C0


def image_point(point_m) -> np.ndarray:
    """Reflect a point across the PEC plane z=0."""
    point = np.asarray(point_m, dtype=float)

    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("point_m must be a finite 3D point")

    reflected = point.copy()
    reflected[2] *= -1.0
    return reflected


def scalar_green_function(
    receiver_m,
    source_m,
    frequency_hz: float,
) -> complex:
    """Free-space scalar Green function exp(-j*k*r)/(4*pi*r).

    Raises:
        ValueError: if the points coincide, because the kernel is singular.
    """
    receiver = np.asarray(receiver_m, dtype=float)
    source = np.asarray(source_m, dtype=float)

    if receiver.shape != (3,) or source.shape != (3,):
        raise ValueError("Receiver and source must be 3D points")

    if not np.all(np.isfinite(receiver)) or not np.all(np.isfinite(source)):
        raise ValueError("Receiver and source must be finite")

    k = wavenumber(frequency_hz)
    distance = float(np.linalg.norm(receiver - source))

    if distance <= 0.0:
        raise ValueError(
            "Green function is singular at zero separation; "
            "use singularity-aware integration for self interactions"
        )

    return complex(
        np.exp(-1j * k * distance) / (4.0 * np.pi * distance)
    )


def pec_green_functions(
    receiver_m,
    source_m,
    frequency_hz: float,
) -> KernelValues:
    """Return direct, image, and charge-potential scalar kernels.

    For a PEC plane, the scalar-potential image contribution has opposite
    sign to the direct charge contribution.

    The returned charge-potential kernel is a scalar Green-function
    combination, not a complete electromagnetic field solution.
    """
    receiver = _validate_point(receiver_m, "receiver_m")
    source = _validate_point(source_m, "source_m")

    direct = scalar_green_function(
        receiver, source, frequency_hz
    )

    reflected_source = image_point(source)

    image = scalar_green_function(
        receiver, reflected_source, frequency_hz
    )

    return KernelValues(
        direct=direct,
        image=image,
        electric_charge_combined=direct - image,
    )


def vector_potential_green_tensor(
    receiver_m,
    source_m,
    frequency_hz: float,
) -> np.ndarray:
    """Return the image-method tensor for the magnetic vector potential.

    A(receiver) is proportional to the integral of this tensor multiplied
    by the source surface-current vector.

    For an electric-current source above a PEC plane, the image-current
    reflection matrix is diag(-1, -1, +1):
      - current parallel to the plane reverses sign;
      - current normal to the plane keeps its sign.

    This is a vector-potential source kernel, not the complete electric-field
    dyadic Green function and not an assembled EFIE matrix.
    """
    receiver = _validate_point(receiver_m, "receiver_m")
    source = _validate_point(source_m, "source_m")

    values = pec_green_functions(
        receiver, source, frequency_hz
    )

    reflection = np.diag([-1.0, -1.0, 1.0])

    return (
        values.direct * np.eye(3, dtype=complex)
        + values.image * reflection
    )


def vector_potential_kernel_times_current(
    receiver_m,
    source_m,
    current_density_a_per_m,
    frequency_hz: float,
) -> np.ndarray:
    """Apply the vector-potential Green tensor to a current vector."""
    current = np.asarray(current_density_a_per_m, dtype=complex)

    if current.shape != (3,):
        raise ValueError(
            "current_density_a_per_m must contain 3 components"
        )

    if not np.all(np.isfinite(current)):
        raise ValueError("Current vector contains NaN or infinity")

    tensor = vector_potential_green_tensor(
        receiver_m, source_m, frequency_hz
    )

    return tensor @ current
