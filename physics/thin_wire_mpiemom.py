from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from geometry.bend_monopole import BendMonopoleGeometry, create_bend_monopole

SOLVER_VERSION = "adjacent-near-singular-pec-vector-v2"


C0 = 299_792_458.0
MU0 = 4.0e-7 * np.pi
EPS0 = 8.854_187_8128e-12
ETA0 = np.sqrt(MU0 / EPS0)


@dataclass(frozen=True)
class WireNode:
    """Centerline node."""

    index: int
    x_m: float
    y_m: float
    z_m: float


@dataclass(frozen=True)
class WireElement:
    """Straight centerline element between two nodes."""

    index: int
    start_node: int
    end_node: int
    length_m: float
    tx: float
    ty: float
    tz: float


@dataclass
class ThinWireMesh:
    """Piecewise-linear wire mesh."""

    nodes: list[WireNode]
    elements: list[WireElement]
    feed_node: int
    open_end_node: int
    radius_m: float

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        return len(self.elements)


@dataclass
class MoMResult:
    """Result returned by the solver."""

    Z: np.ndarray
    V: np.ndarray
    I: np.ndarray
    feed_current_A: complex
    input_impedance_ohm: complex
    condition_number: float
    mesh: ThinWireMesh
    port_current_A: Optional[complex] = None
    port_work_identity_relative_error: Optional[float] = None
    input_power_W: Optional[float] = None
    excitation_mode: str = "point_node"


@dataclass(frozen=True)
class DistributedFeedPort:
    """Fixed physical impressed-field port on the thin-wire centerline.

    ``raw_profile`` is a real dimensionless shape as a function of global
    centerline arclength in metres. It is normalized numerically over the
    declared physical support; support is never inferred from the mesh.
    This reduced port does not model coaxial cross-sectional fields.
    """

    support_start_m: float
    support_length_m: float
    raw_profile: Callable[[np.ndarray], np.ndarray]
    profile_name: str
    integration_order: int = 32
    phasor_convention: str = "peak"

    def __post_init__(self) -> None:
        if not np.isfinite(self.support_start_m) or self.support_start_m < 0:
            raise ValueError("support_start_m must be finite and non-negative")
        if not np.isfinite(self.support_length_m) or self.support_length_m <= 0:
            raise ValueError("support_length_m must be finite and positive")
        if not callable(self.raw_profile):
            raise TypeError("raw_profile must be callable")
        if not self.profile_name.strip():
            raise ValueError("profile_name must be a non-empty description")
        if self.integration_order < 2:
            raise ValueError("integration_order must be >= 2")
        if self.phasor_convention not in {"peak", "rms"}:
            raise ValueError("phasor_convention must be 'peak' or 'rms'")


def wavelength_m(frequency_hz: float) -> float:
    return C0 / frequency_hz


def wavenumber(frequency_hz: float) -> float:
    return 2.0 * np.pi / wavelength_m(frequency_hz)



def build_mesh(
    *,
    vertical_length_mm: float,
    horizontal_length_mm: float = 0.0,
    bend_angle_deg: float = 90.0,
    segment_length_mm: float = 2.5,
    wire_radius_mm: float = 1.0,
) -> ThinWireMesh:
    """
    Build a piecewise-linear centerline mesh for a monopole.

    Each arm is divided into equal segments whose lengths do not exceed
    segment_length_mm. The final segment may be shorter so that the
    requested arm lengths are represented exactly.

    The vertical arm begins at the feed node. If a horizontal arm is
    specified, it extends in the positive x direction from the top bend.

    This is an equivalent thin-wire centerline model, not a full
    rectangular-strip electromagnetic model.
    """
    if not np.isfinite(vertical_length_mm) or vertical_length_mm <= 0:
        raise ValueError("vertical_length_mm must be finite and positive")

    if not np.isfinite(horizontal_length_mm) or horizontal_length_mm < 0:
        raise ValueError(
            "horizontal_length_mm must be finite and non-negative"
        )

    if not np.isfinite(segment_length_mm) or segment_length_mm <= 0:
        raise ValueError("segment_length_mm must be finite and positive")

    if not np.isfinite(wire_radius_mm) or wire_radius_mm <= 0:
        raise ValueError("wire_radius_mm must be finite and positive")

    if horizontal_length_mm > 0 and not np.isclose(
        bend_angle_deg, 90.0
    ):
        raise ValueError("Only a 90-degree bend is supported")

    def make_axis_nodes(length_mm: float) -> np.ndarray:
        n_segments = max(
            1, int(np.ceil(length_mm / segment_length_mm))
        )
        return np.linspace(0.0, length_mm, n_segments + 1)

    nodes = []
    elements = []

    def add_node(x_mm: float, y_mm: float) -> int:
        index = len(nodes)
        nodes.append(
            WireNode(
                index=index,
                x_m=x_mm * 1e-3,
                y_m=y_mm * 1e-3,
                z_m=0.0,
            )
        )
        return index

    def add_element(start_node: int, end_node: int) -> None:
        start = nodes[start_node]
        end = nodes[end_node]

        dx = end.x_m - start.x_m
        dy = end.y_m - start.y_m
        dz = end.z_m - start.z_m

        length_m = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        if length_m <= 0:
            raise ValueError("Mesh contains a zero-length element")

        elements.append(
            WireElement(
                index=len(elements),
                start_node=start_node,
                end_node=end_node,
                length_m=length_m,
                tx=dx / length_m,
                ty=dy / length_m,
                tz=dz / length_m,
            )
        )

    # Vertical arm: feed at y = 0, bend at y = vertical_length_mm.
    y_values = make_axis_nodes(vertical_length_mm)
    vertical_node_indices = []

    for y_mm in y_values:
        vertical_node_indices.append(add_node(0.0, float(y_mm)))

    for i in range(len(vertical_node_indices) - 1):
        add_element(
            vertical_node_indices[i],
            vertical_node_indices[i + 1],
        )

    # Horizontal arm: starts at the existing bend node.
    if horizontal_length_mm > 0:
        x_values = make_axis_nodes(horizontal_length_mm)
        bend_node = vertical_node_indices[-1]

        previous_node = bend_node
        for x_mm in x_values[1:]:
            current_node = add_node(
                float(x_mm),
                vertical_length_mm,
            )
            add_element(previous_node, current_node)
            previous_node = current_node

    return ThinWireMesh(
        nodes=nodes,
        elements=elements,
        feed_node=0,
        open_end_node=len(nodes) - 1,
        radius_m=wire_radius_mm * 1e-3,
    )



def straight_mesh(
    length_mm: float = 60.0,
    segment_length_mm: float = 2.5,
    wire_radius_mm: float = 1.0,
) -> ThinWireMesh:
    return build_mesh(
        vertical_length_mm=length_mm,
        horizontal_length_mm=0.0,
        segment_length_mm=segment_length_mm,
        wire_radius_mm=wire_radius_mm,
    )


def bend_mesh_from_geometry(
    geometry: BendMonopoleGeometry,
    wire_radius_mm: Optional[float] = None,
) -> ThinWireMesh:
    """
    Convert the project's BendMonopoleGeometry into the solver mesh.
    """
    if wire_radius_mm is None:
        wire_radius_mm = geometry.strip_width_mm / 2.0

    nodes: list[WireNode] = []

    # Recover nodes from the segment chain.
    first = geometry.segments[0]
    nodes.append(WireNode(0, first.x1 * 1e-3, first.y1 * 1e-3, 0.0))

    for i, seg in enumerate(geometry.segments):
        nodes.append(WireNode(
            i + 1,
            seg.x2 * 1e-3,
            seg.y2 * 1e-3,
            0.0,
        ))

    elements: list[WireElement] = []
    for i, seg in enumerate(geometry.segments):
        dx = (seg.x2 - seg.x1) * 1e-3
        dy = (seg.y2 - seg.y1) * 1e-3
        dz = 0.0
        length = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        elements.append(
            WireElement(
                index=i,
                start_node=i,
                end_node=i + 1,
                length_m=length,
                tx=dx / length,
                ty=dy / length,
                tz=0.0,
            )
        )

    return ThinWireMesh(
        nodes=nodes,
        elements=elements,
        feed_node=geometry.feed_segment_index,
        open_end_node=len(nodes) - 1,
        radius_m=wire_radius_mm * 1e-3,
    )


def gauss_legendre(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return nodes/weights on [-1,1]."""
    if order < 2:
        raise ValueError("Quadrature order must be >= 2")
    return np.polynomial.legendre.leggauss(order)


def element_quadrature(
    mesh: ThinWireMesh,
    element_index: int,
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return quadrature data for one element.

    Returns:
        points: (Q,3) Cartesian coordinates
        weights: (Q,) ds weights
        basis_left: (Q,) local hat basis value at left node
        basis_right: (Q,) local hat basis value at right node
    """
    e = mesh.elements[element_index]
    p0 = mesh.nodes[e.start_node]
    p1 = mesh.nodes[e.end_node]

    xi, wi = gauss_legendre(order)

    # xi=-1 -> left node, xi=+1 -> right node.
    u = 0.5 * (xi + 1.0)

    points = np.column_stack([
        p0.x_m + u * (p1.x_m - p0.x_m),
        p0.y_m + u * (p1.y_m - p0.y_m),
        p0.z_m + u * (p1.z_m - p0.z_m),
    ])

    weights = wi * (e.length_m / 2.0)

    basis_left = 1.0 - u
    basis_right = u

    s_local = u * e.length_m

    return points, weights, basis_left, basis_right, s_local


def green_regularized(
    distance_m: np.ndarray,
    *,
    frequency_hz: float,
    radius_m: float,
) -> np.ndarray:
    """
    Ordinary free-space Green function for non-self interactions.

    Same-element self interaction is handled explicitly in the Galerkin
    assembler using the finite-radius kernel

        R_eff = sqrt((s - s')^2 + a^2).

    Using max(R, a) globally makes near/self interactions change
    artificially as the mesh is refined.
    """
    k = wavenumber(frequency_hz)

    r = np.asarray(distance_m, dtype=float)

    if np.any(r <= 0.0):
        raise ValueError(
            "green_regularized received a non-positive distance. "
            "Handle same-element self interaction with the finite-radius "
            "kernel first."
        )

    return np.exp(-1j * k * r) / (4.0 * np.pi * r)



def _is_adjacent(em: WireElement, en: WireElement) -> bool:
    """Return True when two distinct elements share exactly one node."""
    if em.index == en.index:
        return False
    return len({em.start_node, em.end_node}.intersection({en.start_node, en.end_node})) == 1


def _adjacent_pair_quadrature(
    mesh: ThinWireMesh,
    observation_element: WireElement,
    source_element: WireElement,
    *,
    base_order: int,
):
    """Endpoint-clustered tensor quadrature for an adjacent element pair.

    The common node is where the direct centerline kernel varies most
    rapidly. The t -> t^2 map clusters points at that endpoint. A local
    finite-radius kernel is used only for this near-singular pair.
    """
    shared = {observation_element.start_node, observation_element.end_node}.intersection(
        {source_element.start_node, source_element.end_node}
    )
    if len(shared) != 1:
        raise ValueError("Adjacent pair must share exactly one node")
    shared = next(iter(shared))

    obs_shared_at_start = observation_element.start_node == shared
    src_shared_at_start = source_element.start_node == shared

    # Local refinement: adjacent pairs get more quadrature than ordinary pairs.
    order = max(16, 2 * int(base_order))
    xi, wi = gauss_legendre(order)
    t = 0.5 * (xi + 1.0)
    wt = 0.5 * wi

    # Cluster quadrature at the common endpoint.
    u0 = t * t
    wu0 = wt * (2.0 * t)

    def data(element: WireElement, shared_at_start: bool):
        u = u0 if shared_at_start else (1.0 - u0)
        p0 = mesh.nodes[element.start_node]
        p1 = mesh.nodes[element.end_node]
        points = np.column_stack([
            p0.x_m + u * (p1.x_m - p0.x_m),
            p0.y_m + u * (p1.y_m - p0.y_m),
            p0.z_m + u * (p1.z_m - p0.z_m),
        ])
        weights = wu0 * element.length_m
        return points, weights, 1.0 - u, u

    return (*data(observation_element, obs_shared_at_start),
            *data(source_element, src_shared_at_start))

def assemble_galerkin_matrix(
    mesh: ThinWireMesh,
    *,
    frequency_hz: float,
    quadrature_order: int = 8,
    include_pec_image: bool = False,
    image_scalar_sign: float = -1.0,
    image_vector_sign_vertical: float = +1.0,
    image_vector_sign_horizontal: float = -1.0,
) -> np.ndarray:
    """
    Assemble the mixed-potential Galerkin matrix.

    Unknowns are nodal current amplitudes for all nodes except the open
    endpoint. The basis functions are standard piecewise-linear hats.

    For the direct interaction:

        Z = j*k*eta * A
            - j*eta/k * Phi

    where the scalar-potential term uses derivatives of the basis
    functions rather than numerical derivatives of G.

    Element-pair treatment:
        SELF         : finite-radius same-element kernel
        ADJACENT     : endpoint-clustered near-singular quadrature plus
                       local finite-radius kernel
        NON_ADJACENT : ordinary Gauss-Legendre centerline kernel

    For PEC image interaction, the source coordinates are reflected across
    y=0. The vector-potential interaction uses the component-wise reflected
    source tangent (-tx, +ty, -tz); the scalar-potential image sign is
    controlled independently by image_scalar_sign.

    image_vector_sign_vertical and image_vector_sign_horizontal are retained
    for call compatibility with older scripts. They are no longer used:
    a scalar orientation-dependent sign is not valid for oblique segments.
    """
    k = wavenumber(frequency_hz)
    eta = ETA0

    # Exclude the open-end node. Its current is constrained to zero.
    unknown_nodes = list(range(mesh.open_end_node))
    node_to_col = {node: col for col, node in enumerate(unknown_nodes)}

    n_unknown = len(unknown_nodes)
    Z = np.zeros((n_unknown, n_unknown), dtype=complex)

    # Precompute quadrature for every element.
    qdata = [
        element_quadrature(mesh, e.index, quadrature_order)
        for e in mesh.elements
    ]

    # For every pair of source/observation elements, integrate all
    # combinations of local basis functions.
    for em in mesh.elements:
        # Ordinary quadrature for the observation element. Adjacent pairs
        # replace this locally with endpoint-clustered quadrature.
        xm, wm, bm_left, bm_right, sm = qdata[em.index]

        dphi_m = {
            em.start_node: -1.0 / em.length_m,
            em.end_node: +1.0 / em.length_m,
        }
        tm = np.array([em.tx, em.ty, em.tz])

        for en in mesh.elements:
            is_self = em.index == en.index
            is_adjacent = _is_adjacent(em, en)

            if is_adjacent:
                (
                    xmo, wmo, bmo_left, bmo_right,
                    xns, wns, bns_left, bns_right,
                ) = _adjacent_pair_quadrature(
                    mesh, em, en, base_order=quadrature_order
                )
                sm_pair = None
                sn_pair = None
            else:
                xmo, wmo = xm, wm
                bmo_left, bmo_right = bm_left, bm_right
                xns, wns, bns_left, bns_right, sn_pair = qdata[en.index]
                sm_pair = sm

            obs_basis = [
                (em.start_node, bmo_left),
                (em.end_node, bmo_right),
            ]
            src_basis = [
                (en.start_node, bns_left),
                (en.end_node, bns_right),
            ]

            dphi_n = {
                en.start_node: -1.0 / en.length_m,
                en.end_node: +1.0 / en.length_m,
            }
            tn = np.array([en.tx, en.ty, en.tz])

            delta = xmo[:, None, :] - xns[None, :, :]
            R = np.linalg.norm(delta, axis=2)

            if is_self:
                # Same-element finite-radius regularization.
                ds = sm_pair[:, None] - sn_pair[None, :]
                R_kernel = np.sqrt(ds * ds + mesh.radius_m * mesh.radius_m)
                G = green_regularized(
                    R_kernel,
                    frequency_hz=frequency_hz,
                    radius_m=mesh.radius_m,
                )
            elif is_adjacent:
                # Dedicated adjacent near-singular kernel. The endpoint-
                # clustered rule resolves the local variation; the radius
                # prevents the centerline kernel from becoming singular at
                # the common node.
                R_kernel = np.sqrt(R * R + mesh.radius_m * mesh.radius_m)
                G = green_regularized(
                    R_kernel,
                    frequency_hz=frequency_hz,
                    radius_m=mesh.radius_m,
                )
            else:
                # Non-adjacent interaction: ordinary centerline kernel.
                G = green_regularized(
                    R,
                    frequency_hz=frequency_hz,
                    radius_m=mesh.radius_m,
                )

            tangent_dot = float(np.dot(tm, tn))
            W = wmo[:, None] * wns[None, :]

            for node_m, phi_m in obs_basis:
                if node_m not in node_to_col:
                    continue
                col_m = node_to_col[node_m]
                phi_m = np.asarray(phi_m)

                for node_n, phi_n in src_basis:
                    if node_n not in node_to_col:
                        continue
                    col_n = node_to_col[node_n]
                    phi_n = np.asarray(phi_n)

                    A_integral = np.sum(
                        W * phi_m[:, None] * phi_n[None, :] * tangent_dot * G
                    )
                    phi_integral = np.sum(
                        W * dphi_m[node_m] * dphi_n[node_n] * G
                    )

                    # Free-space (direct) interaction.
                    Z[col_m, col_n] += (
                        1j * k * eta * A_integral
                        - 1j * eta / k * phi_integral
                    )

                    if include_pec_image:
                        # PEC image is deliberately unchanged from the validated
                        # baseline. Only the direct adjacent interaction is
                        # altered in this step.
                        xn_img = xns.copy()
                        xn_img[:, 1] *= -1.0
                        delta_img = xmo[:, None, :] - xn_img[None, :, :]
                        R_img = np.linalg.norm(delta_img, axis=2)
                        G_img = green_regularized(
                            R_img,
                            frequency_hz=frequency_hz,
                            radius_m=mesh.radius_m,
                        )

                        # PEC plane is y=0. The reflected source-current
                        # vector has its tangential x/z components reversed
                        # and its normal y component preserved:
                        # t_n_image = (-t_nx, +t_ny, -t_nz).
                        # Use the full component-wise dot product; a single
                        # source-orientation sign is incorrect for oblique wires.
                        image_tangent_dot = float(
                            -tm[0] * tn[0]
                            + tm[1] * tn[1]
                            - tm[2] * tn[2]
                        )

                        A_img = np.sum(
                            W * phi_m[:, None] * phi_n[None, :]
                            * image_tangent_dot * G_img
                        )
                        phi_img = np.sum(
                            W * dphi_m[node_m] * dphi_n[node_n] * G_img
                        )

                        Z[col_m, col_n] += (
                            1j * k * eta * A_img
                            - 1j * eta / k * image_scalar_sign * phi_img
                        )

    return Z


def delta_gap_excitation(
    mesh: ThinWireMesh,
    *,
    voltage_V: complex = 1.0 + 0.0j,
) -> np.ndarray:
    """
    Delta-gap drive at the feed node.

    The voltage is applied to the first current basis coefficient.
    For the current project feed_node=0, this is the first unknown.

    This is a numerical excitation convention. The input impedance is
    Z_in = V / I_feed under this convention.
    """
    if mesh.feed_node == mesh.open_end_node:
        raise ValueError("Feed node cannot be the open endpoint")

    unknown_nodes = list(range(mesh.open_end_node))
    node_to_col = {node: col for col, node in enumerate(unknown_nodes)}

    V = np.zeros(len(unknown_nodes), dtype=complex)
    V[node_to_col[mesh.feed_node]] = voltage_V
    return V


def distributed_port_coefficients(
    mesh: ThinWireMesh,
    port: DistributedFeedPort,
) -> tuple[np.ndarray, float]:
    """Integrate a normalized fixed-support port profile against wire hats.

    Returns ``(c, normalization_integral)`` where ``c_i=integral f_i e_p ds``.
    Integration is clipped exactly to the overlap of the physical support
    and each element, including support boundaries inside elements.
    """
    if not isinstance(port, DistributedFeedPort):
        raise TypeError("port must be a DistributedFeedPort")

    node_xyz = np.asarray(
        [[node.x_m, node.y_m, node.z_m] for node in mesh.nodes], dtype=float
    )
    arc = np.concatenate((
        [0.0], np.cumsum(np.linalg.norm(np.diff(node_xyz, axis=0), axis=1))
    ))
    start = port.support_start_m
    stop = start + port.support_length_m
    total_length = float(arc[-1])
    tolerance = 32.0 * np.finfo(float).eps * max(1.0, total_length)
    if stop > total_length + tolerance:
        raise ValueError("distributed port support extends beyond the wire")
    stop = min(stop, total_length)

    xi, wi = np.polynomial.legendre.leggauss(port.integration_order)
    unit_x = 0.5 * (xi + 1.0)
    unit_w = 0.5 * wi

    def evaluate_raw(s: np.ndarray) -> np.ndarray:
        values = np.asarray(port.raw_profile(s), dtype=complex)
        values = np.broadcast_to(values, s.shape)
        if not np.all(np.isfinite(values)):
            raise ValueError("raw_profile returned non-finite values")
        if np.any(np.abs(values.imag) > 1e-13):
            raise ValueError("raw_profile must be real for work-conjugate port pairing")
        return values.real.astype(float, copy=False)

    # Normalize on the declared physical interval, independent of element size.
    s_norm = start + port.support_length_m * unit_x
    raw_norm = evaluate_raw(s_norm)
    normalization = float(port.support_length_m * np.dot(unit_w, raw_norm))
    absolute_integral = float(port.support_length_m * np.dot(unit_w, np.abs(raw_norm)))
    if (
        not np.isfinite(normalization)
        or not np.isfinite(absolute_integral)
        or absolute_integral == 0.0
        or abs(normalization) <= 1e-12 * absolute_integral
    ):
        raise ValueError("raw_profile has zero or invalid integral on its support")

    c = np.zeros(mesh.open_end_node, dtype=float)
    for element in mesh.elements:
        s0, s1 = float(arc[element.start_node]), float(arc[element.end_node])
        left, right = max(s0, start), min(s1, stop)
        if right <= left:
            continue
        s = left + (right-left) * unit_x
        e = evaluate_raw(s) / normalization
        weights = (right-left) * unit_w * e
        u = (s-s0) / (s1-s0)
        local = (float(np.dot(weights, 1.0-u)), float(np.dot(weights, u)))
        if element.start_node < mesh.open_end_node:
            c[element.start_node] += local[0]
        if element.end_node < mesh.open_end_node:
            c[element.end_node] += local[1]
    return c, normalization


def distributed_port_excitation(
    mesh: ThinWireMesh,
    port: DistributedFeedPort,
    *,
    voltage_V: complex,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return tested RHS, work-conjugate coefficients, and raw normalization."""
    c, normalization = distributed_port_coefficients(mesh, port)
    # Positive sign matches the existing production convention Z I = V.
    return complex(voltage_V) * c, c, normalization


def work_conjugate_port_current(
    coefficients: np.ndarray,
    current_coefficients: np.ndarray,
) -> complex:
    """Evaluate I_p = sum_i c_i I_i for real Galerkin port coefficients."""
    c = np.asarray(coefficients)
    current = np.asarray(current_coefficients)
    if c.ndim != 1 or current.shape != c.shape:
        raise ValueError("port and current coefficient vectors must be matching 1-D arrays")
    if np.iscomplexobj(c) and np.any(np.abs(c.imag) > 1e-13):
        raise ValueError("work-conjugate coefficients must be real")
    return complex(np.dot(c.real, current))


def port_average_power(
    voltage_V: complex,
    current_A: complex,
    *,
    phasor_convention: str,
) -> float:
    """Compute average port power for peak or RMS phasors."""
    if phasor_convention == "peak":
        factor = 0.5
    elif phasor_convention == "rms":
        factor = 1.0
    else:
        raise ValueError("phasor_convention must be 'peak' or 'rms'")
    return float(factor * np.real(complex(voltage_V) * np.conjugate(complex(current_A))))


def solve_mom(
    mesh: ThinWireMesh,
    *,
    frequency_hz: float,
    voltage_V: complex = 1.0 + 0.0j,
    quadrature_order: int = 8,
    include_pec_image: bool = False,
    image_scalar_sign: float = -1.0,
    feed_port: Optional[DistributedFeedPort] = None,
) -> MoMResult:
    """Assemble and solve the thin-wire EFIE."""
    Z = assemble_galerkin_matrix(
        mesh,
        frequency_hz=frequency_hz,
        quadrature_order=quadrature_order,
        include_pec_image=include_pec_image,
        image_scalar_sign=image_scalar_sign,
    )

    if feed_port is None:
        V = delta_gap_excitation(mesh, voltage_V=voltage_V)
        port_current = None
        work_error = None
        input_power = None
        excitation_mode = "point_node"
    else:
        V, port_coefficients, _ = distributed_port_excitation(
            mesh, feed_port, voltage_V=voltage_V
        )
        port_current = None
        work_error = None
        input_power = None
        excitation_mode = "distributed_work_conjugate"

    condition_number = float(np.linalg.cond(Z))

    I = np.linalg.solve(Z, V)

    if feed_port is None:
        feed_col = mesh.feed_node
        if feed_col < 0 or feed_col >= mesh.open_end_node:
            raise ValueError("Feed node is outside the unknown set")
        feed_current = I[feed_col]
        if not np.isfinite(feed_current) or abs(feed_current) == 0.0:
            raise ZeroDivisionError(
                "Feed-node current is zero or non-finite; cannot calculate impedance"
            )
        Zin = voltage_V / feed_current
    else:
        port_current = work_conjugate_port_current(port_coefficients, I)
        if not np.isfinite(port_current) or abs(port_current) == 0.0:
            raise ZeroDivisionError(
                "Distributed port current is zero or non-finite; cannot calculate impedance"
            )
        feed_col = mesh.feed_node
        feed_current = (
            I[feed_col]
            if 0 <= feed_col < mesh.open_end_node
            else complex(np.nan, np.nan)
        )
        Zin = voltage_V / port_current
        work_left = np.vdot(V, I)
        work_right = np.conjugate(voltage_V) * port_current
        work_error = float(abs(work_left-work_right) / max(abs(work_right), np.finfo(float).tiny))
        input_power = port_average_power(
            voltage_V, port_current, phasor_convention=feed_port.phasor_convention
        )

    return MoMResult(
        Z=Z,
        V=V,
        I=I,
        feed_current_A=feed_current,
        input_impedance_ohm=Zin,
        condition_number=condition_number,
        mesh=mesh,
        port_current_A=port_current,
        port_work_identity_relative_error=work_error,
        input_power_W=input_power,
        excitation_mode=excitation_mode,
    )


def reconstruct_nodal_currents(
    result: MoMResult,
) -> np.ndarray:
    """
    Reconstruct current at all mesh nodes.

    The open endpoint is explicitly set to zero.
    """
    currents = np.zeros(result.mesh.n_nodes, dtype=complex)
    unknown_nodes = list(range(result.mesh.open_end_node))
    currents[unknown_nodes] = result.I
    return currents


def run_straight_reference(
    *,
    length_mm: float = 60.0,
    segment_length_mm: float = 2.5,
    wire_radius_mm: float = 1.0,
    frequency_hz: float = 1.0e9,
    quadrature_order: int = 8,
) -> MoMResult:
    """
    Run the free-space straight-wire reference problem.

    This is the first verification problem. It deliberately excludes
    the PEC image until the free-space formulation passes basic
    convergence and current-shape checks.
    """
    mesh = straight_mesh(
        length_mm=length_mm,
        segment_length_mm=segment_length_mm,
        wire_radius_mm=wire_radius_mm,
    )

    return solve_mom(
        mesh,
        frequency_hz=frequency_hz,
        quadrature_order=quadrature_order,
        include_pec_image=False,
    )


def verify_straight_reference() -> None:
    print("=" * 78)
    print("THIN-WIRE EFIE / GALERKIN REFERENCE VERIFICATION")
    print("=" * 78)

    frequency_hz = 1.0e9
    length_mm = 60.0
    radius_mm = 1.0
    segment_mm = 2.5

    print(f"Frequency       : {frequency_hz / 1e9:.3f} GHz")
    print(f"Wire length     : {length_mm:.2f} mm")
    print(f"Wire radius     : {radius_mm:.2f} mm")
    print(f"Segment length  : {segment_mm:.2f} mm")

    result = run_straight_reference(
        length_mm=length_mm,
        segment_length_mm=segment_mm,
        wire_radius_mm=radius_mm,
        frequency_hz=frequency_hz,
        quadrature_order=8,
    )

    currents = reconstruct_nodal_currents(result)

    print()
    print(f"Nodes           : {result.mesh.n_nodes}")
    print(f"Elements        : {result.mesh.n_elements}")
    print(f"Matrix shape    : {result.Z.shape}")
    print(f"Finite matrix   : {np.all(np.isfinite(result.Z))}")
    print(f"Condition number: {result.condition_number:.6e}")
    print(f"Feed current    : {result.feed_current_A.real:+.6e} "
          f"{result.feed_current_A.imag:+.6e}j A")
    print(f"Input impedance : {result.input_impedance_ohm.real:+.6f} "
          f"{result.input_impedance_ohm.imag:+.6f}j ohm")

    print()
    print("Current samples:")
    sample_indices = np.linspace(
        0,
        result.mesh.n_nodes - 1,
        min(8, result.mesh.n_nodes),
        dtype=int,
    )

    for idx in sample_indices:
        mag = abs(currents[idx])
        phase = np.angle(currents[idx], deg=True)
        print(
            f"  node {idx:3d}  "
            f"y={result.mesh.nodes[idx].y_m * 1e3:8.3f} mm  "
            f"|I|={mag:.6e} A  "
            f"phase={phase:+8.3f} deg"
        )

    checks = {
        "finite_matrix": np.all(np.isfinite(result.Z)),
        "square_matrix": result.Z.shape[0] == result.Z.shape[1],
        "solved_finite": np.all(np.isfinite(result.I)),
        "open_end_zero": np.isclose(currents[-1], 0.0, atol=1e-14),
        "nonzero_feed": abs(result.feed_current_A) > 1e-12,
    }

    print()
    passed = 0
    for name, ok in checks.items():
        print(f"{name:20s}: {'PASS' if ok else 'FAIL'}")
        passed += int(ok)

    print(f"{passed}/{len(checks)} software checks PASS")

    print()
    print("NOTE:")
    print("A software PASS is not yet a physics validation.")
    print("Next step is mesh convergence at 5.0, 2.5 and 1.25 mm,")
    print("followed by PEC-image validation and then the bent geometry.")


if __name__ == "__main__":
    verify_straight_reference()

@dataclass
class InteractionDiagnostics:
    """Frobenius-norm diagnostics for EFIE interaction categories."""
    direct_self: float
    direct_adjacent: float
    direct_nonadjacent: float
    image_self: float
    image_adjacent: float
    image_nonadjacent: float
    total_direct: float
    total_image: float
    total: float


def _interaction_class(em_index: int, en_index: int) -> str:
    """Classify an element pair by topological separation."""
    if em_index == en_index:
        return "self"
    if _is_adjacent(
        # The diagnostic caller supplies actual elements; this helper is
        # retained for compatibility with the previous verification module.
        WireElement(em_index, 0, 1, 1.0, 0.0, 1.0, 0.0),
        WireElement(en_index, 0 if abs(em_index-en_index)==1 else 2, 1 if abs(em_index-en_index)==1 else 3, 1.0, 0.0, 1.0, 0.0),
    ):
        return "adjacent"
    return "nonadjacent"


def assemble_galerkin_matrix_with_diagnostics(
    mesh: ThinWireMesh,
    *,
    frequency_hz: float,
    quadrature_order: int = 16,
    include_pec_image: bool = True,
    image_scalar_sign: float = -1.0,
    image_vector_sign_vertical: float = +1.0,
    image_vector_sign_horizontal: float = -1.0,
) -> tuple[np.ndarray, InteractionDiagnostics]:
    """Assemble the production matrix and track interaction-category norms.

    This function mirrors ``assemble_galerkin_matrix`` for direct and
    PEC-image interactions, including the component-wise reflected source
    tangent for a PEC plane at y=0 and adjacent near-singular quadrature.
    It exists only for verification/diagnostics.
    """
    k = wavenumber(frequency_hz)
    eta = ETA0
    unknown_nodes = list(range(mesh.open_end_node))
    node_to_col = {node: col for col, node in enumerate(unknown_nodes)}
    n_unknown = len(unknown_nodes)
    Z = np.zeros((n_unknown, n_unknown), dtype=complex)

    category_matrices = {
        "direct_self": np.zeros_like(Z),
        "direct_adjacent": np.zeros_like(Z),
        "direct_nonadjacent": np.zeros_like(Z),
        "image_self": np.zeros_like(Z),
        "image_adjacent": np.zeros_like(Z),
        "image_nonadjacent": np.zeros_like(Z),
    }

    qdata = [element_quadrature(mesh, e.index, quadrature_order) for e in mesh.elements]

    for em in mesh.elements:
        xm, wm, bm_left, bm_right, sm = qdata[em.index]
        dphi_m = {em.start_node: -1.0 / em.length_m, em.end_node: +1.0 / em.length_m}
        tm = np.array([em.tx, em.ty, em.tz])

        for en in mesh.elements:
            is_self = em.index == en.index
            is_adjacent = _is_adjacent(em, en)
            category = "self" if is_self else ("adjacent" if is_adjacent else "nonadjacent")

            if is_adjacent:
                (xmo, wmo, bmo_left, bmo_right,
                 xns, wns, bns_left, bns_right) = _adjacent_pair_quadrature(
                    mesh, em, en, base_order=quadrature_order
                )
                sm_pair = sn_pair = None
            else:
                xmo, wmo, bmo_left, bmo_right, sm_pair = qdata[em.index]
                xns, wns, bns_left, bns_right, sn_pair = qdata[en.index]

            src_basis = [(en.start_node, bns_left), (en.end_node, bns_right)]
            obs_basis = [(em.start_node, bmo_left), (em.end_node, bmo_right)]
            dphi_n = {en.start_node: -1.0 / en.length_m, en.end_node: +1.0 / en.length_m}
            tn = np.array([en.tx, en.ty, en.tz])

            R = np.linalg.norm(xmo[:, None, :] - xns[None, :, :], axis=2)
            if is_self:
                ds = sm_pair[:, None] - sn_pair[None, :]
                R_kernel = np.sqrt(ds * ds + mesh.radius_m * mesh.radius_m)
                G = green_regularized(R_kernel, frequency_hz=frequency_hz, radius_m=mesh.radius_m)
            elif is_adjacent:
                R_kernel = np.sqrt(R * R + mesh.radius_m * mesh.radius_m)
                G = green_regularized(R_kernel, frequency_hz=frequency_hz, radius_m=mesh.radius_m)
            else:
                G = green_regularized(R, frequency_hz=frequency_hz, radius_m=mesh.radius_m)

            W = wmo[:, None] * wns[None, :]
            tangent_dot = float(np.dot(tm, tn))

            if include_pec_image:
                xn_img = xns.copy()
                xn_img[:, 1] *= -1.0
                R_img = np.linalg.norm(xmo[:, None, :] - xn_img[None, :, :], axis=2)
                G_img = green_regularized(R_img, frequency_hz=frequency_hz, radius_m=mesh.radius_m)
                image_tangent_dot = float(
                    -tm[0] * tn[0]
                    + tm[1] * tn[1]
                    - tm[2] * tn[2]
                )

            for node_m, phi_m in obs_basis:
                if node_m not in node_to_col:
                    continue
                col_m = node_to_col[node_m]
                for node_n, phi_n in src_basis:
                    if node_n not in node_to_col:
                        continue
                    col_n = node_to_col[node_n]

                    A_integral = np.sum(W * phi_m[:, None] * phi_n[None, :] * tangent_dot * G)
                    phi_integral = np.sum(W * dphi_m[node_m] * dphi_n[node_n] * G)
                    direct = 1j * k * eta * A_integral - 1j * eta / k * phi_integral
                    Z[col_m, col_n] += direct
                    category_matrices[f"direct_{category}"][col_m, col_n] += direct

                    if include_pec_image:
                        A_img = np.sum(
                            W * phi_m[:, None] * phi_n[None, :]
                            * image_tangent_dot * G_img
                        )
                        phi_img = np.sum(
                            W * dphi_m[node_m] * dphi_n[node_n] * G_img
                        )
                        image = (
                            1j * k * eta * A_img
                            - 1j * eta / k * image_scalar_sign * phi_img
                        )
                        Z[col_m, col_n] += image
                        category_matrices[f"image_{category}"][col_m, col_n] += image

    direct_matrix = sum(
        (category_matrices[k] for k in ("direct_self", "direct_adjacent", "direct_nonadjacent")),
        start=np.zeros_like(Z),
    )
    image_matrix = sum(
        (category_matrices[k] for k in ("image_self", "image_adjacent", "image_nonadjacent")),
        start=np.zeros_like(Z),
    )

        # ---------------------------------------------------------------
    # PAIRWISE FROBENIUS INNER-PRODUCT AUDIT
    # Diagnostic only: no changes to assembled matrix Z.
    # ---------------------------------------------------------------

    def print_pairwise_audit(prefix, names):
        print(f"\n{prefix} PAIRWISE FROBENIUS AUDIT")

        matrices = {
            name: category_matrices[f"{prefix.lower()}_{name}"]
            for name in names
        }

        for i, name_a in enumerate(names):
            for name_b in names[i + 1:]:
                A = matrices[name_a]
                B = matrices[name_b]

                inner = np.vdot(A, B)
                norm_product = (
                    np.linalg.norm(A, "fro")
                    * np.linalg.norm(B, "fro")
                )

                cosine = (
                    inner.real / norm_product
                    if norm_product > 0
                    else 0.0
                )

                print(
                    f"{name_a:12s} vs {name_b:12s} | "
                    f"Re(inner)={inner.real:.8e} | "
                    f"Im(inner)={inner.imag:.8e} | "
                    f"cosine={cosine:.8f}"
                )

    print_pairwise_audit(
        "direct",
        ("self", "adjacent", "nonadjacent"),
    )

    print_pairwise_audit(
        "image",
        ("self", "adjacent", "nonadjacent"),
    )

    d = InteractionDiagnostics(
        direct_self=float(np.linalg.norm(category_matrices["direct_self"], ord="fro")),
        direct_adjacent=float(np.linalg.norm(category_matrices["direct_adjacent"], ord="fro")),
        direct_nonadjacent=float(np.linalg.norm(category_matrices["direct_nonadjacent"], ord="fro")),
        image_self=float(np.linalg.norm(category_matrices["image_self"], ord="fro")),
        image_adjacent=float(np.linalg.norm(category_matrices["image_adjacent"], ord="fro")),
        image_nonadjacent=float(np.linalg.norm(category_matrices["image_nonadjacent"], ord="fro")),
        total_direct=float(np.linalg.norm(direct_matrix, ord="fro")),
        total_image=float(np.linalg.norm(image_matrix, ord="fro")),
        total=float(np.linalg.norm(Z, ord="fro")),
    )
    return Z, d

