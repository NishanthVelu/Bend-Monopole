"""Initial 304-point frequency-dependent experiment design."""

from itertools import product

from design_space.wavelength_scaling import (
    calculate_quarter_wave_design,
)

FREQUENCIES_GHZ = [
    0.50 + 0.25 * i
    for i in range(19)
]

HORIZONTAL_LENGTHS_MM = [
    0.1, 0.25, 0.5, 1.0,
    2.0, 3.0, 4.0, 5.0,
    7.5, 10.0, 12.5, 15.0,
    20.0, 22.5, 25.0, 30.0,
]


def generate_experiment_design():

    configurations = []

    for frequency, horizontal in product(
        FREQUENCIES_GHZ,
        HORIZONTAL_LENGTHS_MM,
    ):

        design = calculate_quarter_wave_design(frequency)

        configurations.append({
            "frequency_ghz": frequency,
            "frequency_hz": design.frequency_hz,
            "wavelength_mm": design.wavelength_mm,
            "vertical_length_mm": design.vertical_length_mm,
            "horizontal_length_mm": horizontal,
            "bend_angle_deg": 90.0,
        })

    return configurations


if __name__ == "__main__":

    configurations = generate_experiment_design()

    print("Frequency-dependent experiment design")
    print("-" * 55)
    print("Frequency samples:", len(FREQUENCIES_GHZ))
    print("Horizontal samples:", len(HORIZONTAL_LENGTHS_MM))
    print("Total configurations:", len(configurations))

    print("\nFirst five configurations:")
    for config in configurations[:5]:
        print(config)

    print("\nLast configuration:")
    print(configurations[-1])

    assert len(configurations) == 304
