from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

# Explicit CPU-only runtime. No CUDA initialization or GPU requirement.
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

from inference.on_demand_mom import solve_user_geometry
from continuous_surrogate.predict import ContinuousCNOPredictor
from continuous_surrogate.predict_direct_nodal_path import DirectNodalPathPredictor

ROOT = Path(__file__).resolve().parent
CONTINUOUS_CNO_PATH = ROOT / "continuous_surrogate/checkpoints/continuous_surrogate_xy_v4_focused_candidate.pt"
DIRECT_NODAL_PATH = (
    ROOT / "continuous_surrogate/checkpoints/direct_nodal_path_v3_current_finetuned.pt"
)

@st.cache_resource(show_spinner=False)
def load_cpu_predictor(checkpoint_path: str):
    """Load the CNO once per Streamlit process; always keep it on CPU."""
    return ContinuousCNOPredictor(checkpoint_path, device="cpu")


@st.cache_resource(show_spinner=False)
def load_direct_nodal_predictor(checkpoint_path: str):
    """Load the dedicated direct-nodal current model and its training bounds on CPU."""
    predictor = DirectNodalPathPredictor(checkpoint_path, device="cpu")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    predictor.training_parameter_bounds = checkpoint.get("training_parameter_bounds", {})
    predictor.training_samples = len(checkpoint.get("train_indices", []))
    predictor.validation_samples = len(checkpoint.get("validation_indices", []))
    return predictor

def enforce_current_boundary_conditions(
    current_a: np.ndarray,
    distance_mm: np.ndarray,
) -> np.ndarray:
    """
    Enforce only the open-circuit endpoint condition.

    Do not anchor feed current using an impedance from a
    separate model.
    """
    current = np.asarray(current_a, dtype=np.complex128).copy()
    distance = np.asarray(distance_mm, dtype=np.float64)

    if current.ndim != 1 or distance.ndim != 1:
        raise ValueError("Current and distance must be 1-D arrays.")

    if current.shape != distance.shape or len(current) < 2:
        raise ValueError("Current and distance arrays must match.")

    if not np.isfinite(current.real).all():
        raise ValueError("Non-finite real current values.")

    if not np.isfinite(current.imag).all():
        raise ValueError("Non-finite imaginary current values.")

    if not np.isfinite(distance).all():
        raise ValueError("Non-finite distance values.")

    if np.any(np.diff(distance) <= 0):
        raise ValueError("Distance must be strictly increasing.")

    # Open-circuit endpoint: current must be zero.
    current[-1] = 0.0 + 0.0j

    return current

def make_antenna_3d_plot(vertical_mm: float, horizontal_mm: float) -> plt.Figure:
    """Small 3D schematic of the L-shaped monopole; not an EM CAD model."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(4.35, 2.55), dpi=110)
    ax = fig.add_subplot(111, projection="3d")

    span = max(vertical_mm, horizontal_mm, 30.0) * 0.55
    gx = np.array([-span, span, span, -span, -span])
    gy = np.array([-span, -span, span, span, -span])
    gz = np.zeros_like(gx)
    xx = np.array([[-span, span], [-span, span]])
    yy = np.array([[-span, -span], [span, span]])
    ax.plot_surface(xx, yy, np.zeros((2, 2)), color="#94a3b8", alpha=0.22, shade=False)
    ax.plot(gx, gy, gz, color="#64748b", linewidth=0.65, alpha=0.8)

    # Bent conductor and feed point.
    ax.plot([0, 0], [0, 0], [0, vertical_mm], color="#f59e0b", linewidth=3.5)
    ax.plot([0, horizontal_mm], [0, 0], [vertical_mm, vertical_mm],
            color="#f59e0b", linewidth=3.5)
    ax.scatter([0], [0], [0], color="#ef4444", s=14, depthshade=False)
    ax.scatter([0], [0], [vertical_mm], color="#fbbf24", s=12, depthshade=False)

    ax.text(0, span * 0.13, vertical_mm * 0.52, f"V={vertical_mm:.1f} mm",
            color="#f8fafc", fontsize=5.5)
    ax.text(horizontal_mm * 0.28, span * 0.13, vertical_mm * 1.04,
            f"H={horizontal_mm:.1f} mm", color="#f8fafc", fontsize=5.5)
    ax.set_title("3D antenna view", color="#f8fafc", fontsize=7.5, weight="bold", pad=0)
    ax.set_xlim(-span * 0.12, max(horizontal_mm * 1.18, span * 0.28))
    ax.set_ylim(-span * 0.28, span * 0.28)
    ax.set_zlim(0, vertical_mm * 1.12)
    ax.view_init(elev=24, azim=-58)
    try:
        ax.set_box_aspect((max(horizontal_mm, 1), max(vertical_mm * 0.34, 1), vertical_mm))
    except Exception:
        pass

    # Hide numeric X/Y/Z ticks and axis labels: they clutter this compact schematic.
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.pane.set_facecolor((0.05, 0.07, 0.11, 0.0))
            axis.pane.set_edgecolor((0.20, 0.25, 0.32, 0.35))
            axis.line.set_color((0.20, 0.25, 0.32, 0.0))
        except Exception:
            pass
    fig.patch.set_facecolor("#0d121c")
    ax.set_facecolor("#0d121c")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03)
    return fig


def make_antenna_2d_plot(vertical_mm: float, horizontal_mm: float) -> plt.Figure:
    """Compact 2D glowing L-shaped diagram matching the supplied reference."""
    fig, ax = plt.subplots(figsize=(4.35, 2.55), dpi=110)
    bg = "#111a27"
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    # Normalized drawing space keeps the schematic balanced for all supported sizes.
    x_left = -0.42 * max(horizontal_mm, 10.0)
    x_right = horizontal_mm * 1.22
    y_bottom = -vertical_mm * 0.18
    y_top = vertical_mm * 1.30
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(y_bottom, y_top)
    ax.axis("off")

    plate_y = -vertical_mm * 0.105
    plate_h = vertical_mm * 0.085
    plate_left = -0.34 * max(horizontal_mm, 10.0)
    plate_right = horizontal_mm * 1.10
    ax.add_patch(plt.Rectangle(
        (plate_left, plate_y), plate_right - plate_left, plate_h,
        facecolor="#aeb7c3", edgecolor="#7d8998", linewidth=0.55, zorder=1
    ))

    # Warm conductor glow and bright copper/gold core.
    ax.plot([0, 0, horizontal_mm], [0, vertical_mm, vertical_mm],
            color="#f59e0b", linewidth=7.0, alpha=0.20,
            solid_capstyle="round", zorder=3)
    ax.plot([0, 0, horizontal_mm], [0, vertical_mm, vertical_mm],
            color="#ffb52e", linewidth=3.0, solid_capstyle="round", zorder=4)
    ax.scatter([0], [0], color="#ff4258", s=18, zorder=6)

    # Vertical dimension arrow and label.
    x_dim = -0.19 * max(horizontal_mm, 10.0)
    ax.annotate("", xy=(x_dim, vertical_mm), xytext=(x_dim, 0),
                arrowprops={"arrowstyle": "<->", "color": "#e6edf7", "lw": 0.8})
    ax.text(x_dim - 0.035 * max(horizontal_mm, 10.0), vertical_mm * 0.56,
            "V", color="#f8fafc", fontsize=7, weight="bold", ha="right", va="center")
    ax.text(x_dim - 0.035 * max(horizontal_mm, 10.0), vertical_mm * 0.47,
            "[Vertical\narm length]", color="#c6d2e1", fontsize=4.2,
            ha="right", va="center", linespacing=0.9)

    # Horizontal dimension arrow above the arm, like the supplied reference.
    y_dim = vertical_mm * 1.105
    ax.annotate("", xy=(horizontal_mm, y_dim), xytext=(0, y_dim),
                arrowprops={"arrowstyle": "->", "color": "#e6edf7", "lw": 0.8})
    ax.text(horizontal_mm * 0.5, y_dim + vertical_mm * 0.055,
            "H", color="#f8fafc", fontsize=7, weight="bold", ha="center", va="bottom")
    ax.text(horizontal_mm * 0.5, y_dim - vertical_mm * 0.018,
            "[Horizontal arm length]", color="#c6d2e1", fontsize=4.0,
            ha="center", va="top")

    ax.annotate("90° Bend", xy=(horizontal_mm * 0.08, vertical_mm * 0.12),
                xytext=(horizontal_mm * 0.30, vertical_mm * 0.34),
                color="#e6edf7", fontsize=4.8,
                arrowprops={"arrowstyle": "-", "color": "#cbd5e1", "lw": 0.55})
    ax.text(plate_left + (plate_right - plate_left) * 0.76,
            plate_y + plate_h * 0.50, "Ground Plane", color="#536174",
            fontsize=4.8, ha="center", va="center")
    ax.text(0, plate_y - vertical_mm * 0.025, "Feed Point (0 mm)",
            color="#f8fafc", fontsize=4.4, ha="center", va="top")

    ax.set_title("2D antenna view", color="#f8fafc", fontsize=7.5, weight="bold", pad=1)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.04)
    return fig


# ---------------------------------------------------------------------
# Screenshot-inspired UI: sidebar geometry controls + main prediction area.
C0 = 299_792_458.0
VERTICAL_MIN_MM, VERTICAL_MAX_MM = 40.0, 120.0
HORIZONTAL_MIN_MM, HORIZONTAL_MAX_MM = 0.1, 50.0
DEFAULT_VERTICAL_MM, DEFAULT_HORIZONTAL_MM = 80.0, 20.0
DEFAULT_FREQUENCY_GHZ = C0 / (4.0 * DEFAULT_VERTICAL_MM / 1000.0) / 1e9

st.set_page_config(
    page_title="Bent Monopole Antenna CNO vs MoM",
    page_icon="📡",
    layout="wide",
)
st.markdown("""
<style>
    .stApp { background: #080b11; }
    [data-testid="stSidebar"] {
        background: #0d121c;
        border-right: 1px solid #303949;
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
    .block-container {
        max-width: 100%;
        padding: 1.45rem 1.15rem 1.5rem 0.95rem;
    }
    [data-testid="stSidebar"] {
        min-width: 21rem;
        max-width: 21rem;
    }
    [data-testid="stMainBlockContainer"] {
        overflow-x: hidden;
    }
    .main-title {
        display: block; position: relative; overflow: visible;
        font-size: 1.9rem; font-weight: 900; line-height: 1.45;
        letter-spacing: 0.01em; color: #f8fafc;
        margin: 0.2rem 0 0.45rem 0; padding: 0.35rem 0 0.25rem 0;
        min-height: 3.25rem;
    }
    .main-subtitle {
        display: block; color: #d5deeb; font-size: 0.92rem;
        line-height: 1.5; margin: 0 0 1.1rem 0;
    }
    .section-note { color: #a8b8cc; font-size: 0.82rem; }
    .geometry-watermark {
        min-height: 260px; width: 100%; display: flex;
        flex-direction: column; align-items: center; justify-content: center;
        border: 1px dashed #465366; border-radius: 12px;
        background: linear-gradient(145deg, #101827, #0b111b);
        color: #8b9bb0; text-align: center; padding: 24px;
    }
    .geometry-watermark .wm-title {
        font-size: 1.05rem; font-weight: 800; letter-spacing: .16em;
        color: #a9b8ca; opacity: .72;
    }
    .geometry-watermark .wm-subtitle {
        margin-top: 8px; font-size: .78rem; color: #718198;
    }
    .info-note {
        background: #102943; border: 1px solid #1c466d; color: #e2efff;
        border-radius: 9px; padding: 11px 13px; font-size: 0.84rem;
        line-height: 1.45; margin: 0.45rem 0 0.6rem 0;
    }
    div[data-testid="stMetric"] {
        background: #121a27; border: 1px solid #303b4d;
        border-radius: 9px; padding: 9px 11px; min-height: 76px;
    }
    div[data-testid="stMetricLabel"] { color: #c4d5e9; font-size: 0.78rem; }
    div[data-testid="stMetricValue"] { color: #f0f5ff; font-size: 1.25rem; }
    div.stButton > button[kind="primary"],
    div.stDownloadButton > button {
        background: #ff354c; border: 1px solid #ff354c; color: white;
        border-radius: 8px; min-height: 40px; font-weight: 650;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stDownloadButton > button:hover {
        background: #e92d43; border-color: #e92d43; color: white;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #303b4d; border-radius: 9px;
    }
    [data-testid="stSidebar"] .stRadio label { font-size: 0.84rem; }
    [data-testid="stSidebar"] [data-testid="stNumberInput"] { margin-bottom: -0.25rem; }
    hr { border-color: #303846; }
</style>
""", unsafe_allow_html=True)

# ------------------------------- Sidebar -------------------------------
with st.sidebar:
    st.markdown("### 📡 Antenna Geometry")
    st.markdown("### ⚙ Geometry Selection")
    mode = st.radio(
        "Dimension representation",
        ["Absolute", "Elliptical"],
        index=0,
        key="spatial8_dimension_representation",
        help="Absolute = mm. Elliptical = normalized V/λ₀ and H/λ₀.",
    )
    FREQUENCY_UNITS = {
        "mHz": 1e-3,
        "Hz": 1.0,
        "kHz": 1e3,
        "MHz": 1e6,
        "GHz": 1e9,
        "THz": 1e12,
    }

    def _convert_frequency_unit():
        old_unit = st.session_state.get("spatial8_frequency_unit_previous", "GHz")
        new_unit = st.session_state.get("spatial8_frequency_unit", "GHz")
        old_value = float(st.session_state.get("spatial8_frequency_value", DEFAULT_FREQUENCY_GHZ))
        if old_unit in FREQUENCY_UNITS and new_unit in FREQUENCY_UNITS:
            st.session_state["spatial8_frequency_value"] = (
                old_value * FREQUENCY_UNITS[old_unit] / FREQUENCY_UNITS[new_unit]
            )
        st.session_state["spatial8_frequency_unit_previous"] = new_unit

    if "spatial8_frequency_unit" not in st.session_state:
        st.session_state["spatial8_frequency_unit"] = "GHz"
    if "spatial8_frequency_unit_previous" not in st.session_state:
        st.session_state["spatial8_frequency_unit_previous"] = st.session_state["spatial8_frequency_unit"]
    if "spatial8_frequency_value" not in st.session_state:
        st.session_state["spatial8_frequency_value"] = float(
            st.session_state.get("spatial8_frequency_ghz", DEFAULT_FREQUENCY_GHZ)
        )

    frequency_steps = {
        "mHz": 0.001,
        "Hz": 1.0,
        "kHz": 0.001,
        "MHz": 0.000001,
        "GHz": 0.000001,
        "THz": 0.000000001,
    }
    frequency_value_col, frequency_unit_col = st.columns([2.1, 1], gap="small")
    with frequency_value_col:
        frequency_value = st.number_input(
            "Operating frequency",
            min_value=1e-12, max_value=1e15,
            value=float(st.session_state["spatial8_frequency_value"]),
            step=frequency_steps[st.session_state["spatial8_frequency_unit"]],
            format="%.9g", key="spatial8_frequency_value",
            help="Enter a positive frequency and select its unit.",
        )
    with frequency_unit_col:
        frequency_unit = st.selectbox(
            "Unit",
            options=list(FREQUENCY_UNITS.keys()),
            key="spatial8_frequency_unit",
            on_change=_convert_frequency_unit,
            help="Supported units: mHz, Hz, kHz, MHz, GHz and THz.",
        )
    requested_frequency_hz = float(frequency_value) * FREQUENCY_UNITS[frequency_unit]
    frequency_ghz = requested_frequency_hz / 1e9
    wavelength_mm = C0 / requested_frequency_hz * 1000.0
    if mode == "Absolute":
        vertical = st.number_input(
            "Vertical arm length V (mm)", min_value=1e-6,
            value=None, placeholder="Enter vertical length",
            step=0.1, format="%.6f", key="spatial8_absolute_vertical",
            help="Enter the vertical arm length in millimetres.",
        )
        horizontal = st.number_input(
            "Horizontal arm length H (mm)", min_value=0.0,
            value=None, placeholder="Enter horizontal length",
            step=0.1, format="%.6f", key="spatial8_absolute_horizontal",
            help="Enter the horizontal arm length in millimetres.",
        )
    else:
        default_lambda = C0 / (DEFAULT_FREQUENCY_GHZ * 1e9) * 1000.0
        vertical_norm = st.number_input(
            "Normalized vertical length V/λ₀",
            min_value=1e-9, value=None,
            placeholder="Enter V/λ₀",
            step=0.01, format="%.6f", key="spatial8_elliptical_vertical",
        )
        horizontal_norm = st.number_input(
            "Normalized horizontal length H/λ₀",
            min_value=0.0, value=None,
            placeholder="Enter H/λ₀",
            step=0.01, format="%.6f", key="spatial8_elliptical_horizontal",
        )
        vertical = (
            float(vertical_norm) * wavelength_mm
            if vertical_norm is not None else None
        )
        horizontal = (
            float(horizontal_norm) * wavelength_mm
            if horizontal_norm is not None else None
        )
        if vertical is not None and horizontal is not None:
            st.caption(
                f"Converted dimensions: V = {vertical:.3f} mm | H = {horizontal:.3f} mm"
            )
    st.caption(f"Free-space wavelength λ₀ = {wavelength_mm:.4f} mm")
    # Keep the prediction control immediately below the input fields.
    st.divider()

# Blank geometry inputs remain unset. Never pass NaN/None into Matplotlib or the solver.
requested_vertical = float(vertical) if vertical is not None else float("nan")
requested_horizontal = float(horizontal) if horizontal is not None else float("nan")
input_valid = (
    np.isfinite(requested_vertical)
    and np.isfinite(requested_horizontal)
    and np.isfinite(requested_frequency_hz)
    and requested_vertical > 0.0
    and requested_horizontal >= 0.0
    and requested_frequency_hz > 0.0
)

with st.sidebar:
    if not input_valid:
        st.error("Enter a positive vertical length, a non-negative horizontal length, and a positive operating frequency.")
    predict = st.button(
        "▷ Run Prediction", type="primary", use_container_width=True,
        disabled=not input_valid,
    )

if predict:
    st.session_state.pop("spatial8_error", None)
    try:
        with st.spinner("Running the continuous CNO prediction and the independent direct EFIE/MoM reference..."):
            # Calculate the independent MoM reference first.
            # CNO will then be evaluated at the exact same conductor-node
            # coordinates, preventing a coordinate/order mismatch in the
            # current-profile comparison.
            mom = solve_user_geometry(
                requested_vertical,
                requested_horizontal,
                requested_frequency_hz,
                wire_radius_mm=1.0,
                quadrature_order=8,
                include_pec_image=False,
            )

            cno = None
            cno_error = None
            if CONTINUOUS_CNO_PATH.is_file():
                try:
                    predictor = load_cpu_predictor(str(CONTINUOUS_CNO_PATH))
                    cno_node_xyz_mm = np.asarray(mom.node_xyz_mm, dtype=float)

                    if cno_node_xyz_mm.ndim != 2 or cno_node_xyz_mm.shape[1] != 3:
                        raise ValueError(
                            "MoM node coordinates must have shape (N, 3); "
                            f"received {cno_node_xyz_mm.shape}."
                        )

                    cno = predictor.predict(
                        requested_vertical,
                        requested_horizontal,
                        requested_frequency_hz,
                        cno_node_xyz_mm,
                    )

                    # Keep XY-v4 as the impedance model. Replace only its
                    # current profile with the separately trained direct-nodal
                    # path model when that checkpoint is available and valid.
                    cno["impedance_model"] = "continuous_xy_v4"
                    cno["current_model"] = "xy_v4_fallback"
                    cno["current_physical_validation"] = "NOT_ESTABLISHED"
                    cno["current_out_of_training_envelope"] = False
                    cno["current_model_error"] = None

                    if DIRECT_NODAL_PATH.is_file():
                        try:
                            current_predictor = load_direct_nodal_predictor(
                                str(DIRECT_NODAL_PATH)
                            )
                            direct_result = current_predictor.predict(
                                requested_vertical,
                                requested_horizontal,
                                requested_frequency_hz,
                                np.asarray(mom.distance_mm, dtype=float),
                            )
                            direct_current = np.asarray(
                                direct_result["current_a"], dtype=complex
                            )
                            mom_current = np.asarray(mom.current_a, dtype=complex)
                            if direct_current.shape != mom_current.shape:
                                raise ValueError(
                                    "Direct-nodal current shape does not match MoM nodes: "
                                    f"{direct_current.shape} vs {mom_current.shape}."
                                )
                            if not (
                                np.isfinite(direct_current.real).all()
                                and np.isfinite(direct_current.imag).all()
                            ):
                                raise ValueError(
                                    "Direct-nodal model returned non-finite current values."
                                )

                            # Apply physically motivated endpoint constraints using only
# the CNO model's own impedance and the conductor geometry.
                            direct_current = enforce_current_boundary_conditions(
                            current_a=direct_current,
                            distance_mm=np.asarray(mom.distance_mm, dtype=float),
                            )

                            cno["current_a"] = direct_current
                            cno["current_model"] = "direct_nodal_path_v2_bc_corrected"
                            cno["current_physical_validation"] = direct_result.get(
                                "physical_validation", "NOT_ESTABLISHED"
                            )
                            cno["current_training_samples"] = (
                                current_predictor.training_samples
                            )
                            cno["current_validation_samples"] = (
                                current_predictor.validation_samples
                            )

                            bounds = current_predictor.training_parameter_bounds
                            v_bounds = bounds.get("V_mm", [-np.inf, np.inf])
                            h_bounds = bounds.get("H_mm", [-np.inf, np.inf])
                            f_bounds = bounds.get("frequency_hz", [-np.inf, np.inf])
                            cno["current_out_of_training_envelope"] = not (
                                v_bounds[0] <= requested_vertical <= v_bounds[1]
                                and h_bounds[0] <= requested_horizontal <= h_bounds[1]
                                and f_bounds[0] <= requested_frequency_hz <= f_bounds[1]
                            )
                        except Exception as current_exc:
                            # Keep the XY-v4 current as a clearly labelled
                            # fallback; do not discard a valid impedance result.
                            cno["current_model_error"] = str(current_exc)
                            cno["current_model"] = "xy_v4_fallback"
                    else:
                        cno["current_model_error"] = (
                            f"Direct-nodal checkpoint not found: {DIRECT_NODAL_PATH}"
                        )
                except Exception as cno_exc:
                    cno_error = str(cno_exc)

            st.session_state["spatial8_result"] = {
                "requested_vertical": requested_vertical,
                "requested_horizontal": requested_horizontal,
                "requested_frequency_hz": requested_frequency_hz,
                "vertical": requested_vertical,
                "horizontal": requested_horizontal,
                "frequency_hz": requested_frequency_hz,
                "input_mode": mode,
                "impedance": mom.impedance_ohm,
                "feed_current": mom.feed_current_a,
                "condition_number": mom.condition_number,
                "segment_length_mm": mom.segment_length_mm,
                "n_elements": mom.n_elements,
                "wavelength_mm": mom.wavelength_mm,
                "distance_mm": mom.distance_mm,
                "current_a": mom.current_a,
                "node_xyz_mm": mom.node_xyz_mm,
                "cno": cno,
                "cno_error": cno_error,
                "warnings": mom.warnings,
            }
    except Exception as exc:
        st.session_state.pop("spatial8_result", None)
        st.session_state["spatial8_error"] = str(exc)

# ------------------------------- Main panel -------------------------------
st.markdown(
    '<div class="main-title">📡 Bent Monopole Antenna CNO vs MoM</div>'
    '<div class="main-subtitle">Continuous CNO prediction compared against an on-demand thin-wire EFIE/MoM reference '
    'for a 90° bent monopole antenna</div>',
    unsafe_allow_html=True,
)
st.divider()
st.markdown("### 📐 Antenna Geometry")
if input_valid:
    st.caption(
        f"V = {requested_vertical:.2f} mm | H = {requested_horizontal:.2f} mm | bend angle = 90°"
    )
else:
    st.caption("Enter the antenna dimensions to preview the 90° bent monopole geometry.")

# Do not construct geometry plots until both dimensions are valid. This prevents
# Matplotlib's 'axis limits cannot be NaN or Inf' error on initially blank inputs.
view3d_col, view2d_col = st.columns([1, 1], gap="small")
if input_valid:
    with view3d_col:
        antenna_3d_fig = make_antenna_3d_plot(requested_vertical, requested_horizontal)
        st.pyplot(antenna_3d_fig, use_container_width=True)
        plt.close(antenna_3d_fig)
    with view2d_col:
        antenna_2d_fig = make_antenna_2d_plot(requested_vertical, requested_horizontal)
        st.pyplot(antenna_2d_fig, use_container_width=True)
        plt.close(antenna_2d_fig)
else:
    watermark_html = (
        '<div class="geometry-watermark">'
        '<div class="wm-title">BENT MONOPOLE ANTENNA</div>'
        '<div class="wm-subtitle">Enter V and H dimensions to display the geometry</div>'
        '</div>'
    )
    with view3d_col:
        st.markdown(watermark_html, unsafe_allow_html=True)
    with view2d_col:
        st.markdown(watermark_html, unsafe_allow_html=True)

st.divider()
st.markdown("### 📊 Prediction Results")
st.caption("XY-v4 impedance and direct-nodal current predictions compared with an independent on-demand thin-wire EFIE/MoM reference for the exact user-entered geometry and frequency.")

if st.session_state.get("spatial8_error"):
    st.error("Prediction unavailable for the selected geometry.")
    st.warning(st.session_state["spatial8_error"])

result = st.session_state.get("spatial8_result")
result_is_current = (
    result is not None
    and np.isclose(result.get("requested_vertical", result["vertical"]), requested_vertical)
    and np.isclose(result.get("requested_horizontal", result["horizontal"]), requested_horizontal)
    and np.isclose(result.get("requested_frequency_hz", requested_frequency_hz), requested_frequency_hz)
)
if result is not None and not result_is_current:
    st.caption("Geometry/frequency changed — run prediction to refresh the comparison.")

if result_is_current:
    v_value = float(result["vertical"])
    h_value = float(result["horizontal"])
    f_value = float(result["frequency_hz"])
    zin = complex(result["impedance"])
    current = np.asarray(result["current_a"], dtype=complex)
    distance = np.asarray(result["distance_mm"], dtype=float)
    current_magnitude_ma = np.abs(current) * 1000.0

    cno = result.get("cno")
    metric_cols = st.columns(5, gap="small")
    metric_cols[0].metric("↕ Vertical Arm (V)", f"{v_value:.4f} mm")
    metric_cols[1].metric("↔ Horizontal Arm (H)", f"{h_value:.4f} mm")
    metric_cols[2].metric("∿ Operating Frequency", f"{f_value / 1e9:.8g} GHz")
    metric_cols[3].metric("MoM Zin", f"{zin.real:.3f} + j{zin.imag:.3f} Ω")
    if cno is not None:
        zc = complex(cno["impedance_ohm"])
        metric_cols[4].metric("CNO Zin", f"{zc.real:.3f} + j{zc.imag:.3f} Ω")
    else:
        metric_cols[4].metric("CNO model", "Unavailable")

    # ------------------------------------------------------------------
    # Original three-graph comparison dashboard.
    # Resistance and reactance are plotted over a fixed vertical-arm sweep
    # (40–120 mm, 9 independently evaluated geometries), while H and f remain
    # fixed at the values entered by the user. The sweep controls are removed
    # from the UI; the actual MoM and CNO curves are retained.
    st.markdown("#### 📈 Impedance characteristics and current distribution")

    SWEEP_V_MIN_MM = 40.0
    SWEEP_V_MAX_MM = 120.0
    SWEEP_POINT_COUNT = 9
    wavelength_mm_for_sweep = C0 / f_value * 1000.0
    checkpoint_stamp = (
        CONTINUOUS_CNO_PATH.stat().st_mtime_ns
        if CONTINUOUS_CNO_PATH.exists() else 0
    )
    sweep_key = (
        f"H={h_value:.8g}|f={f_value:.12g}|"
        f"vmin={SWEEP_V_MIN_MM}|vmax={SWEEP_V_MAX_MM}|"
        f"n={SWEEP_POINT_COUNT}|ckpt={checkpoint_stamp}"
    )
    sweep_state = st.session_state.get("spatial8_impedance_sweep")
    if sweep_state is not None and sweep_state.get("key") != sweep_key:
        st.session_state.pop("spatial8_impedance_sweep", None)
        sweep_state = None

    # Run the independent MoM and CNO calculations automatically, without
    # exposing sweep range/point controls or a separate sweep button.
    if cno is not None and sweep_state is None:
        try:
            sweep_predictor = load_cpu_predictor(str(CONTINUOUS_CNO_PATH))
            sweep_verticals = np.linspace(
                SWEEP_V_MIN_MM, SWEEP_V_MAX_MM, SWEEP_POINT_COUNT
            )
            sweep_rows = []
            with st.spinner("Generating resistance and reactance comparison curves..."):
                for sweep_v in sweep_verticals:
                    sweep_mom = solve_user_geometry(
                        float(sweep_v), h_value, f_value,
                        wire_radius_mm=1.0,
                        quadrature_order=8,
                        include_pec_image=False,
                    )
                    sweep_cno = sweep_predictor.predict(
                        float(sweep_v), h_value, f_value,
                        np.asarray(sweep_mom.node_xyz_mm, dtype=float),
                    )
                    z_mom = complex(sweep_mom.impedance_ohm)
                    z_cno = complex(sweep_cno["impedance_ohm"])
                    sweep_rows.append({
                        "V_mm": float(sweep_v),
                        "V_over_lambda": float(sweep_v / wavelength_mm_for_sweep),
                        "mom_R_ohm": float(z_mom.real),
                        "cno_R_ohm": float(z_cno.real),
                        "mom_X_ohm": float(z_mom.imag),
                        "cno_X_ohm": float(z_cno.imag),
                        "delta_Z_ohm": float(abs(z_cno - z_mom)),
                    })
            sweep_state = {
                "key": sweep_key,
                "rows": sweep_rows,
                "h_mm": h_value,
                "frequency_hz": f_value,
            }
            st.session_state["spatial8_impedance_sweep"] = sweep_state
        except Exception as sweep_exc:
            st.session_state.pop("spatial8_impedance_sweep", None)
            st.error(f"Could not generate the resistance/reactance curves: {sweep_exc}")
            sweep_state = None

    graph_fig, graph_axes = plt.subplots(1, 3, figsize=(16.2, 4.25), dpi=125)
    graph_fig.patch.set_facecolor("#ffffff")
    for graph_ax in graph_axes:
        graph_ax.set_facecolor("#ffffff")
        graph_ax.grid(True, color="#d1d5db", linewidth=0.6, alpha=0.75)
        graph_ax.set_axisbelow(True)
        graph_ax.tick_params(colors="#374151", labelsize=8)
        for spine in graph_ax.spines.values():
            spine.set_color("#9ca3af")

    # Graph 1: input resistance, MoM vs CNO across V/lambda_0.
    if sweep_state is not None and sweep_state.get("rows"):
        sweep_df = pd.DataFrame(sweep_state["rows"])
        x_sweep = sweep_df["V_over_lambda"].to_numpy(dtype=float)
        graph_axes[0].plot(
            x_sweep, sweep_df["mom_R_ohm"].to_numpy(dtype=float),
            "--", color="#2383d1", linewidth=1.9, label="MoM",
        )
        graph_axes[0].plot(
            x_sweep, sweep_df["cno_R_ohm"].to_numpy(dtype=float),
            color="#ff7f0e", linewidth=1.9, label="CNO",
        )
        graph_axes[0].set_title("Resistance CNO vs MoM", fontsize=10.5, weight="bold")
        graph_axes[0].set_xlabel("V/λ₀")
        graph_axes[0].set_ylabel("R (Ω)")
        graph_axes[0].legend(loc="best", fontsize=8)

        # Graph 2: input reactance, MoM vs CNO across V/lambda_0.
        graph_axes[1].plot(
            x_sweep, sweep_df["mom_X_ohm"].to_numpy(dtype=float),
            "--", color="#2383d1", linewidth=1.9, label="MoM",
        )
        graph_axes[1].plot(
            x_sweep, sweep_df["cno_X_ohm"].to_numpy(dtype=float),
            color="#ff7f0e", linewidth=1.9, label="CNO",
        )
        graph_axes[1].axhline(0.0, color="#64748b", linewidth=0.7)
        graph_axes[1].set_title("Reactance CNO vs MoM", fontsize=10.5, weight="bold")
        graph_axes[1].set_xlabel("V/λ₀")
        graph_axes[1].set_ylabel("X (Ω)")
        graph_axes[1].legend(loc="best", fontsize=8)
    else:
        for ax, title in zip(
            graph_axes[:2],
            ["Resistance CNO vs MoM", "Reactance CNO vs MoM"],
        ):
            ax.set_title(title, fontsize=10.5, weight="bold")
            ax.set_xlabel("V/λ₀")
            ax.set_ylabel("Ω")
            ax.text(
                0.5, 0.5, "CNO impedance sweep unavailable",
                ha="center", va="center", transform=ax.transAxes,
                color="#64748b", fontsize=8,
            )

    # Graph 3: current magnitude along the exact selected geometry.
    graph_axes[2].plot(
        distance, np.abs(current) * 1000.0,
        "--", color="#2383d1", linewidth=1.9, label="MoM",
    )
    if cno is not None:
        cno_profile_for_plot = np.asarray(cno["current_a"], dtype=complex)
        if cno_profile_for_plot.shape == current.shape:
            graph_axes[2].plot(
                distance, np.abs(cno_profile_for_plot) * 1000.0,
                color="#ff7f0e", linewidth=1.9, label="CNO",
            )
    graph_axes[2].fill_between(
        distance, 0.0, np.abs(current) * 1000.0,
        color="#2383d1", alpha=0.10,
    )
    graph_axes[2].set_title(
        f"Current Distribution CNO vs MoM (V={v_value:.3f} mm)",
        fontsize=10.5, weight="bold",
    )
    graph_axes[2].set_xlabel("Position along conductor (mm)")
    graph_axes[2].set_ylabel("Magnitude (mA)")
    graph_axes[2].legend(loc="best", fontsize=8)

    graph_fig.suptitle(
        f"Bent Monopole — H={h_value:g} mm | f={f_value / 1e9:.8g} GHz",
        fontsize=12, fontweight="bold", color="#111827", y=1.02,
    )
    graph_fig.tight_layout(pad=1.25, w_pad=1.35)
    st.pyplot(graph_fig, use_container_width=True)
    plt.close(graph_fig)

    st.caption(
        f"Input mode: {result.get('input_mode', mode)} | "
        f"V={v_value:.6f} mm | H={h_value:.6f} mm | f={f_value:.9g} Hz | "
        f"Mesh segments={result['n_elements']} | segment length={result['segment_length_mm']:.5g} mm | "
        f"Condition number={result['condition_number']:.5g} | "
        f"Feed current={complex(result['feed_current']).real:.6g} "
        f"{complex(result['feed_current']).imag:+.6g}j A"
    )
    if cno is None:
        cno_error = result.get("cno_error")
        if cno_error:
            st.caption(f"CNO prediction unavailable: {cno_error}")
        else:
            st.caption("CNO checkpoint unavailable; showing the MoM reference only.")
    else:
        zc = complex(cno["impedance_ohm"])
        dz = abs(zc-zin)
        zrel = 100.0*dz/max(abs(zin),1e-12)
        cno_cur = np.asarray(cno["current_a"], dtype=complex)
        if cno_cur.shape != current.shape:
            raise ValueError(
                f"CNO/MoM current array mismatch: {cno_cur.shape} versus {current.shape}."
            )
        current_mae = float(np.mean(np.abs(cno_cur - current)))
        current_rel = 100.0 * current_mae / max(float(np.mean(np.abs(current))), 1e-12)
        real_mae = float(np.mean(np.abs(cno_cur.real - current.real)))
        imag_mae = float(np.mean(np.abs(cno_cur.imag - current.imag)))
        magnitude_mae = float(np.mean(np.abs(np.abs(cno_cur) - np.abs(current))))
        st.markdown(
            f"**MoM vs CNO error:** |ΔZ| = {dz:.5g} Ω ({zrel:.3f}% of |Z_MoM|) · "
            f"Complex-current MAE = {current_mae*1000:.5g} mA ({current_rel:.3f}%) · "
            f"Real MAE = {real_mae*1000:.5g} mA · "
            f"Imaginary MAE = {imag_mae*1000:.5g} mA · "
            f"Magnitude MAE = {magnitude_mae*1000:.5g} mA."
        )
        # Numerical comparison metrics are retained above. The previous
        # stacked diagnostic banners have been removed from the UI as requested.

    profile = pd.DataFrame({
        "distance_along_conductor_mm": distance,
        "current_real_mA": current.real * 1000.0,
        "current_imag_mA": current.imag * 1000.0,
        "current_magnitude_mA": current_magnitude_ma,
    })
    if cno is not None:
        cno_current = np.asarray(cno["current_a"], dtype=complex)
        profile["cno_current_real_mA"] = cno_current.real * 1000.0
        profile["cno_current_imag_mA"] = cno_current.imag * 1000.0
        profile["cno_current_magnitude_mA"] = np.abs(cno_current) * 1000.0
    profile["vertical_length_mm"] = v_value
    profile["horizontal_length_mm"] = h_value
    profile["frequency_hz"] = f_value
    if cno is not None:
        profile["mom_impedance_real_ohm"] = zin.real
        profile["mom_impedance_imag_ohm"] = zin.imag
        profile["cno_impedance_real_ohm"] = complex(cno["impedance_ohm"]).real
        profile["cno_impedance_imag_ohm"] = complex(cno["impedance_ohm"]).imag
    csv_col, preview_col = st.columns([1, 2.2], gap="small")
    with csv_col:
        st.download_button(
            "⬇ Download CSV",
            data=profile.to_csv(index=False).encode("utf-8"),
            file_name=f"bent_monopole_MoM_V{v_value:g}mm_H{h_value:g}mm.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with preview_col:
        with st.expander("› Preview current-distribution data", expanded=False):
            st.dataframe(profile, use_container_width=True, hide_index=True)
else:
    st.caption("Enter V, H and operating frequency in the sidebar, then select Run Prediction.")
