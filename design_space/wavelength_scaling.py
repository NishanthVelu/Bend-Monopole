"""Frequency-dependent quarter-wave antenna design."""

from dataclasses import dataclass

C0 = 299_792_458.0


@dataclass(frozen=True)
class AntennaFrequencyDesign:
    frequency_hz: float
    wavelength_m: float
    wavelength_mm: float
    vertical_length_mm: float


def calculate_quarter_wave_design(
    frequency_ghz: float,
) -> AntennaFrequencyDesign:

    if frequency_ghz <= 0:
        raise ValueError("Frequency must be positive.")

    frequency_hz = frequency_ghz * 1e9
    wavelength_m = C0 / frequency_hz
    wavelength_mm = wavelength_m * 1000.0
    vertical_length_mm = wavelength_mm / 4.0

    return AntennaFrequencyDesign(
        frequency_hz=frequency_hz,
        wavelength_m=wavelength_m,
        wavelength_mm=wavelength_mm,
        vertical_length_mm=vertical_length_mm,
    )
