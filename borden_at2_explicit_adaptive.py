# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti                                            #
# Kalthoff-Winkler dynamic shear - Borden et al. (2012), Section 4.3            #
# AT2 phase field + strain spectral split + one-corrector explicit HHT
# Plane strain, no mechanical damping, no phase-field viscosity        #
# -------------------------------------------------------------------- #
# This file intentionally keeps the naming/style of Mohammad's two
# source codes wherever possible:
#   1) Miehe_ell_00075_eta_0.py  -> d, H, psi_plus, psi_minus, etc.
#   2) main_exp.py               -> u_old/v_old/a_old, beta/gamma,
#                                    row-sum lumped mass, omega_max,
#                                    dt_critical, stability_safety.
# New pieces are clearly marked as BORDEN / DYNAMIC PHASE-FIELD.
# -------------------------------------------------------------------- #

import os
import gc
import time
from pathlib import Path

import meshio
import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from dolfinx import fem, mesh
from dolfinx.io import XDMFFile
from dolfinx.fem import petsc


# ==================================================================== #
# 1. ALL USER-CHANGEABLE INPUTS                                       #
# ==================================================================== #

comm = MPI.COMM_WORLD
rank = comm.rank


def mpi_allreduce_scalar(value, operation):
    """Reduce one scalar without mpi4py's pickle/Comm_dup path."""
    send_buffer = np.asarray([value])
    receive_buffer = np.empty_like(send_buffer)
    comm.Allreduce(send_buffer, receive_buffer, op=operation)
    return receive_buffer[0].item()


def mpi_allgather_float_rows(local_rows, number_columns):
    """Allgather variable-length float rows on the stable world communicator."""
    local_rows = np.ascontiguousarray(
        np.asarray(local_rows, dtype=np.float64).reshape((-1, number_columns))
    )

    local_value_count = np.asarray([local_rows.size], dtype=np.int32)
    value_counts = np.empty(comm.size, dtype=np.int32)
    comm.Allgather(local_value_count, value_counts)

    value_displacements = np.zeros(comm.size, dtype=np.int32)
    if comm.size > 1:
        value_displacements[1:] = np.cumsum(value_counts[:-1], dtype=np.int32)

    gathered_values = np.empty(int(np.sum(value_counts)), dtype=np.float64)
    comm.Allgatherv(
        [local_rows.ravel(), MPI.DOUBLE],
        [gathered_values, value_counts, value_displacements, MPI.DOUBLE],
    )
    return gathered_values.reshape((-1, number_columns))

# ---------- Files / output ----------
# Initial mesh. Switch variants with BORDEN_MESH_FILE (no code editing).
# A mesh coarser than the AMR target is accepted and reported below.
mesh_file = os.environ.get(
    "BORDEN_MESH_FILE", "kalthoff_winkler_half_coarse_AMR.msh"
)
output = os.environ.get(
    "BORDEN_OUTPUT", f"Kalthoff_HHT_TipLocal_AMR_{Path(mesh_file).stem}"
)
output_directory = Path(output)
output_directory.mkdir(parents=True, exist_ok=True)
damage_csv_directory = output_directory / "damage_snapshots_csv"
damage_csv_directory.mkdir(parents=True, exist_ok=True)

# ---------- Borden geometry (SI units: m, s, kg, N, Pa) ----------
# Fig. 12: HALF specimen (x=[0,0.1], y=[0,0.1]) with symmetry at y=0.
# A true, zero-width horizontal notch is built into the mesh. Its two
# surfaces have DUPLICATE, disconnected mesh nodes, except at the tip.
length = 0.100
height = 0.100
initial_crack_length = 0.050
initial_crack_y = 0.025
notch_tip_x = initial_crack_length
notch_tip_y = initial_crack_y

# The Borden crack is NOT a geometric slit.  It is induced through H0.
# Borden notation: ell_0 = 2.5e-4 m.  Miehe/AT2 notation used here:
ell = 3.90e-4                        # Miehe ell = 2*ell_0
ell_0 = 1.95e-4                     # Borden Kalthoff, Section 4.3

# ---------- Borden material properties ----------
E_value = 190.0e9                    # Pa, steel-like specimen
nu_value = 0.30
ro_value = 8000.0                    # kg/m^3
Gc = 2.213e4                         # J/m^2

# Borden Kalthoff Section 4.3 wave speeds.
vd_reference = 5654.0                # m/s
vs_reference = 3022.0                # m/s
vR_reference = 2803.0                # m/s

# Lamé constants for plane strain / 3-D isotropic constitutive law.
lmbda = E_value * nu_value / ((1.0 + nu_value) * (1.0 - 2.0 * nu_value))
mu = E_value / (2.0 * (1.0 + nu_value))

# ---------- AT2 model ----------
# Borden used k = 0 in the reported calculations.  Explicit mechanics
# does not require a nonsingular global stiffness solve, so zero is usable.
k_residual = 0.0
eta_viscosity = 0.0                  # requested: NO phase-field viscosity

# The Kalthoff notch is an ACTUAL discontinuity of the mesh.
# Thus NO Borden tensile-history seed is used (H0=0 initially).
c_initial_crack = 0.0
B_initial_history = 0.0
initial_history_quadrature_degree = 8

# ---------- Kalthoff impact (Borden Fig. 12 and Eq. 100) ----------
# Horizontal prescribed impact velocity on x=0, 0<=y<25mm.
# Ramp linearly to v0 in 1 microsecond, then maintain constant velocity.
impact_v0 = 16.5                     # m/s, HALF of 33 m/s projectile speed
impact_ramp_time = 1.0e-6            # s
traction_sigma = 0.0                 # NOT a traction-driven problem
body_force_value = np.array((0.0, 0.0), dtype=PETSc.ScalarType)

def impact_displacement(t):
    t = max(float(t), 0.0)
    if t <= impact_ramp_time:
        return 0.5 * impact_v0 * t*t / impact_ramp_time
    return impact_v0 * (t - 0.5 * impact_ramp_time)

def impact_velocity(t):
    t = max(float(t), 0.0)
    return impact_v0 * min(t / impact_ramp_time, 1.0)

def impact_acceleration(t):
    return impact_v0 / impact_ramp_time if t < impact_ramp_time else 0.0

# ---------- Explicit integrator and controlled comparison ----------
# Default: Kalthoff-Winkler-style, ONE-corrector explicit HHT-alpha.
# Two Newmark comparison modes are provided to identify whether differences
# arise from the coupling order or the HHT mechanical integrator itself.
#   HHT: mechanics (old d) -> phase field (new d)
#   NEWMARK_MECH_FIRST: central difference, same mechanics-first order
#   NEWMARK_ORIGINAL: the uploaded successful Newmark update, unchanged order
integrator_mode = "HHT"  # HHT | NEWMARK_MECH_FIRST | NEWMARK_ORIGINAL

alpha_hht = -0.1
if integrator_mode == "HHT":
    alpha_m = 1.0
    alpha_f = 1.0 + alpha_hht
    beta = (1.0 - alpha_hht)**2 / 4.0
    gamma = (1.0 - 2.0 * alpha_hht) / 2.0
    hht_stability_denom = gamma + 2.0 * alpha_hht * (gamma - beta)
    if hht_stability_denom <= 0:
        raise ValueError("Invalid HHT stability parameters")
    omega_critical = np.sqrt(2.0 / hht_stability_denom)
elif integrator_mode in ("NEWMARK_MECH_FIRST", "NEWMARK_ORIGINAL"):
    alpha_m = 1.0
    alpha_f = 1.0
    beta = 0.0
    gamma = 0.5
    omega_critical = 2.0
else:
    raise ValueError("Unknown integrator_mode")

# Separate accuracy constraint from the eigenvalue stability condition.
# 0.50 is a deliberately finer HHT test, not a calibrated material value.
# Use 1.0 for a strict like-for-like time-step comparison.
accuracy_time_fraction = 0.50 if integrator_mode == "HHT" else 1.00

# Disable the experimental damage-based step rejection. The earlier controller
# permanently reduced dt by 2**6 near fast damage growth and made the run stall.
# With retries = 0, there is exactly one mechanical corrector and one phase-field
# solve per time step (Borden-style), with no rejected damage trials.
damage_step_control = False
max_damage_increase_per_step = 0.02  # diagnostic only; NOT used to reject steps
max_damage_step_retries = 0
total_time = 100.0e-6                # 100 microseconds, Borden AMR Section 4.4
stability_safety = 0.80

# Use the previous explicit HHT eigenvalue timestep, with the same safety.
# Treat dt_user_max only as a USER MAXIMUM; the actual dt is
# reduced automatically if the explicit stability limit is smaller.
dt_user_max = 1.0e-7

# ---------- NO mechanical damping ----------
eta_M_val = 0.0
eta_K_val = 0.0

# ---------- Adaptive mesh ----------
adaptive_mesh = True
# DOLFINx msh.h = triangle diameter (not Borden's sqrt(area)).
# Target ~0.2 mm diameter gives initial notch-tip cells ~0.14 mm
# after structured 128-grid refinement. Linear P1 differs from Borden NURBS.
adaptive_target_h = 1.95e-4
adaptive_alpha_history = 0.50
adaptive_damage_threshold = 0.50
adaptive_damage_upper = 0.95
adaptive_energy = 0.80

# Borden's c < 0.8 corresponds to d > 0.2 in our notation.
# What should be considered a crack?
adaptive_crack_seed_threshold = 0.20
# How far around the crack should the area be inspected?
adaptive_crack_neighborhood_radius = 3.0 * ell
# At what step intervals should the inspection be performed?
adaptive_check_every = 1
# During each inspection, how many successive mesh refinements should be applied?
# ONE refinement cycle at each online AMR event, rather than repeatedly
# remeshing a just-created mesh within the same dynamics time step.
max_refinement_cycles_per_check = 1
# Limit topology changes to 1 per 0.20 microseconds (up to 500 by 100 us).
# The normal HHT integration steps and their dt are NOT altered by this setting.
amr_min_time_interval = 0.20e-6
# Tip-centered marking radius: does not impose a crack propagation direction.
amr_front_radius = 6.0 * ell
# How many times should the initial crack be refined before starting the analysis?
max_initial_refinement_cycles = 8
# Additional startup-only geometry indicator: there is no initial
# damage field at a REAL, open notch, so the standard d/H AMR marking
# alone would never refine the initial sharp notch tip.
initial_tip_refinement_radius = 8.0 * ell

# A tracked crack must be connected to the actual original notch tip.
# We intentionally do NOT constrain the growth angle or use a symmetry rule.
# Only used to select which physical damage component controls the AMR center.
connected_front_damage_level = 0.50
connected_front_seed_radius = 3.0 * ell

# ---------- Crack-tip tracking ----------
# Borden measured the crack tip on c = 0.25. Since d = 1-c here:
crack_tip_damage_iso = 0.75

# ---------- CSV output ----------
# Scalar histories are recorded every time step.
# Damage-field snapshots are written every 1 microsecond as CSV so the
# full crack-growth sequence can be reconstructed without ParaView.
damage_snapshot_interval = 1.0e-6
progress_every = 100


# ==================================================================== #
# 2. MESH INPUT (kept close to Mohammad's phase-field code)           #
# ==================================================================== #

def build_dolfinx_mesh_from_msh(mesh_file_name):
    """Read Gmsh v2 triangle mesh through meshio, preserving physical tags."""
    if rank == 0:
        msh = meshio.read(mesh_file_name)

        if "triangle" not in msh.cells_dict:
            raise ValueError("The Borden model requires a 2-D triangular mesh.")

        cells_2d = msh.cells_dict["triangle"]
        domain_data = msh.cell_data_dict["gmsh:physical"]["triangle"]

        meshio.write(
            str(output_directory / "borden_model_mesh.xdmf"),
            meshio.Mesh(
                points=msh.points[:, :2],
                cells=[("triangle", cells_2d)],
                cell_data={"name_to_read": [domain_data]},
            ),
        )

        if "line" not in msh.cells_dict:
            raise ValueError("No line cells were found for boundary facet tags.")

        facet_cells = msh.cells_dict["line"]
        facet_data = msh.cell_data_dict["gmsh:physical"]["line"]

        meshio.write(
            str(output_directory / "borden_model_facets.xdmf"),
            meshio.Mesh(
                points=msh.points[:, :2],
                cells=[("line", facet_cells)],
                cell_data={"name_to_read": [facet_data]},
            ),
        )

    comm.barrier()

    with XDMFFile(comm, str(output_directory / "borden_model_mesh.xdmf"), "r") as xdmf:
        domain_local = xdmf.read_mesh(name="Grid")
        cell_tags_local = xdmf.read_meshtags(domain_local, name="Grid")

    domain_local.topology.create_connectivity(
        domain_local.topology.dim - 1,
        domain_local.topology.dim,
    )

    with XDMFFile(comm, str(output_directory / "borden_model_facets.xdmf"), "r") as xdmf:
        facet_tags_local = xdmf.read_meshtags(domain_local, name="Grid")

    return domain_local, cell_tags_local, facet_tags_local


def create_boundary_meshtags(msh):
    """Kalthoff exterior: symmetry y=0, impact left below the notch."""
    tdim_local = msh.topology.dim
    fdim_local = tdim_local - 1
    msh.topology.create_entities(fdim_local)
    msh.topology.create_connectivity(fdim_local, tdim_local)

    bottom_facets = mesh.locate_entities_boundary(
        msh, fdim_local, lambda x: np.isclose(x[1], 0.0, atol=1e-12))
    top_facets = mesh.locate_entities_boundary(
        msh, fdim_local, lambda x: np.isclose(x[1], height, atol=1e-12))
    impact_facets = mesh.locate_entities_boundary(
        msh, fdim_local,
        lambda x: (np.isclose(x[0], 0.0, atol=1e-12)
                   & (x[1] < initial_crack_y - 1e-10)))
    left_upper_facets = mesh.locate_entities_boundary(
        msh, fdim_local,
        lambda x: (np.isclose(x[0], 0.0, atol=1e-12)
                   & (x[1] > initial_crack_y + 1e-10)))
    right_facets = mesh.locate_entities_boundary(
        msh, fdim_local, lambda x: np.isclose(x[0], length, atol=1e-12))

    facets = np.hstack((bottom_facets, top_facets,
                        left_upper_facets, right_facets, impact_facets)).astype(np.int32)
    values = np.hstack((
        np.full(bottom_facets.size, 9, dtype=np.int32),
        np.full(top_facets.size, 10, dtype=np.int32),
        np.full(left_upper_facets.size, 12, dtype=np.int32),
        np.full(right_facets.size, 13, dtype=np.int32),
        np.full(impact_facets.size, 14, dtype=np.int32),
    ))
    order = np.argsort(facets)
    return mesh.meshtags(msh, fdim_local, facets[order], values[order])


def find_kinematic_dofs(msh, V_u_local):
    """Parent-vector DOF indices for x-impact and y-symmetry constraints."""
    fdim_local = msh.topology.dim - 1
    msh.topology.create_entities(fdim_local)
    msh.topology.create_connectivity(fdim_local, msh.topology.dim)
    fimpact = mesh.locate_entities_boundary(
        msh, fdim_local,
        lambda x: (np.isclose(x[0], 0.0, atol=1e-12)
                   & (x[1] < initial_crack_y - 1e-10)))
    fsym = mesh.locate_entities_boundary(
        msh, fdim_local, lambda x: np.isclose(x[1], 0.0, atol=1e-12))
    impact = np.unique(fem.locate_dofs_topological(V_u_local.sub(0), fdim_local, fimpact))
    symmetry = np.unique(fem.locate_dofs_topological(V_u_local.sub(1), fdim_local, fsym))
    if impact.size == 0 or symmetry.size == 0:
        raise ValueError("Kalthoff impact or symmetry boundary has no DOFs")
    return impact.astype(np.int32), symmetry.astype(np.int32)


def enforce_kinematic_state(u_fn, v_fn, a_fn, t):
    """Strongly prescribe the driven and symmetry DOFs (including ghosts)."""
    u_fn.x.array[impact_dofs] = impact_displacement(t)
    v_fn.x.array[impact_dofs] = impact_velocity(t)
    a_fn.x.array[impact_dofs] = impact_acceleration(t)
    for fn in (u_fn, v_fn, a_fn):
        fn.x.array[symmetry_dofs] = 0.0
        fn.x.scatter_forward()


def enforce_trial_displacement(u_fn, t_old, t_next, alpha_f_local):
    """Use the HHT-weighted Dirichlet displacement in force assembly."""
    u_fn.x.array[impact_dofs] = (
        (1.0 - alpha_f_local) * impact_displacement(t_old)
        + alpha_f_local * impact_displacement(t_next)
    )
    u_fn.x.array[symmetry_dofs] = 0.0
    u_fn.x.scatter_forward()


def boundary_reaction_x(f_int_local, a_fn, operators_local):
    """Applied impact reaction per unit thickness: M_L a + f_int at x-DOFs."""
    mvals = operators_local["m_lumped"].array
    fint = f_int_local.array
    ac = a_fn.x.array
    # PETSc vectors expose owned DOFs. Ghost DOFs are excluded from the sum.
    owned = impact_dofs[(impact_dofs < len(fint)) & (impact_dofs < len(mvals))]
    local = np.sum(fint[owned] + mvals[owned] * ac[owned])
    return float(mpi_allreduce_scalar(float(np.real(local)), MPI.SUM))


domain, cell_tags, facet_tags_from_file = build_dolfinx_mesh_from_msh(mesh_file)

# Inspect the initial mesh size without rejecting a user-selected mesh.
_owned_cells = np.arange(
    domain.topology.index_map(domain.topology.dim).size_local, dtype=np.int32
)
_local_mesh_hmax = (
    float(np.max(domain.h(domain.topology.dim, _owned_cells)))
    if _owned_cells.size else 0.0
)
uniform_mesh_hmax = float(mpi_allreduce_scalar(_local_mesh_hmax, MPI.MAX))
if rank == 0:
    print(f"Initial mesh: {mesh_file}", flush=True)
    print(f"Initial mesh max cell diameter = {uniform_mesh_hmax:.9e} m", flush=True)
    if uniform_mesh_hmax > adaptive_target_h * (1.0 + 1.0e-8):
        print(
            "Warning: initial mesh contains cells larger than the AMR target "
            f"({adaptive_target_h:.9e} m); continuing with the selected mesh.",
            flush=True,
        )
    print(
        f"Adaptive refinement: {'ENABLED' if adaptive_mesh else 'DISABLED'}",
        flush=True,
    )
tdim = domain.topology.dim
fdim = tdim - 1
bottom_tag = 9
top_tag = 10
surface_tag = 8
left_tag = 12
right_tag = 13
impact_tag = 14


# ==================================================================== #
# 3. FUNCTION SPACES / STATE VARIABLES                                #
# ==================================================================== #

def create_functionspaces(msh):
    V_u_local = fem.functionspace(msh, ("Lagrange", 1, (2,)))
    V_d_local = fem.functionspace(msh, ("Lagrange", 1))
    V_H_local = fem.functionspace(msh, ("DG", 0))
    return V_u_local, V_d_local, V_H_local


def create_state_functions(V_u_local, V_d_local, V_H_local):
    # Names intentionally follow the two source codes.
    u_old_local = fem.Function(V_u_local, name="u_old")
    v_old_local = fem.Function(V_u_local, name="v_old")
    a_old_local = fem.Function(V_u_local, name="a_old")

    u_new_local = fem.Function(V_u_local, name="u_new")
    v_new_local = fem.Function(V_u_local, name="v_new")
    a_new_local = fem.Function(V_u_local, name="a_new")

    d_local = fem.Function(V_d_local, name="d")
    d_old_local = fem.Function(V_d_local, name="d_old")

    H_local = fem.Function(V_H_local, name="H")
    H_old_local = fem.Function(V_H_local, name="H_old")

    return (
        u_old_local, v_old_local, a_old_local,
        u_new_local, v_new_local, a_new_local,
        d_local, d_old_local, H_local, H_old_local,
    )


V_u, V_d, V_H = create_functionspaces(domain)
(
    u_old, v_old, a_old,
    u_new, v_new, a_new,
    d, d_old, H, H_old,
) = create_state_functions(V_u, V_d, V_H)

impact_dofs, symmetry_dofs = find_kinematic_dofs(domain, V_u)


# ==================================================================== #
# 4. MATERIAL CONSTANTS AND MIEHE/AT2 ENERGY DEFINITIONS              #
# ==================================================================== #

def create_constants(msh):
    return (
        fem.Constant(msh, PETSc.ScalarType(lmbda)),
        fem.Constant(msh, PETSc.ScalarType(mu)),
        fem.Constant(msh, PETSc.ScalarType(Gc)),
        fem.Constant(msh, PETSc.ScalarType(ell)),
        fem.Constant(msh, PETSc.ScalarType(k_residual)),
        fem.Constant(msh, PETSc.ScalarType(ro_value)),
        fem.Constant(msh, np.array(body_force_value, dtype=PETSc.ScalarType)),
        fem.Constant(msh, np.array((0.0, traction_sigma), dtype=PETSc.ScalarType)),
        fem.Constant(msh, np.array((0.0, -traction_sigma), dtype=PETSc.ScalarType)),
    )


(
    lmbda_c, mu_c, Gc_c, ell_c, k_residual_c, ro_c,
    body_force_c, t_top_c, t_bottom_c,
) = create_constants(domain)


def eps(u):
    return ufl.sym(ufl.grad(u))


def positive(x):
    return ufl.max_value(x, 0.0)


def negative(x):
    return ufl.min_value(x, 0.0)


def psi_plus(u):
    # Same 2-D spectral split structure as Mohammad's Miehe code.
    # With 3-D Lamé constants and epsilon_zz = 0, this is plane strain.
    e = eps(u)
    tr_e = ufl.tr(e)
    e00 = e[0, 0]
    e01 = e[0, 1]
    e11 = e[1, 1]
    center = 0.5 * (e00 + e11)
    radius = ufl.sqrt(0.25 * (e00 - e11) ** 2 + e01 ** 2 + 1.0e-16)
    e1 = center + radius
    e2 = center - radius
    return (
        0.5 * lmbda_c * positive(tr_e) ** 2
        + mu_c * (positive(e1) ** 2 + positive(e2) ** 2)
    )


def psi_minus(u):
    e = eps(u)
    tr_e = ufl.tr(e)
    e00 = e[0, 0]
    e01 = e[0, 1]
    e11 = e[1, 1]
    center = 0.5 * (e00 + e11)
    radius = ufl.sqrt(0.25 * (e00 - e11) ** 2 + e01 ** 2 + 1.0e-16)
    e1 = center + radius
    e2 = center - radius
    return (
        0.5 * lmbda_c * negative(tr_e) ** 2
        + mu_c * (negative(e1) ** 2 + negative(e2) ** 2)
    )


def degradation(d_input):
    return (1.0 - d_input) ** 2 + k_residual_c


def psi_elastic(u_input, d_input):
    return degradation(d_input) * psi_plus(u_input) + psi_minus(u_input)


def sigma_0(u_input):
    """Undamaged plane-strain stress used only for the stability K reference."""
    return (
        lmbda_c * ufl.tr(eps(u_input)) * ufl.Identity(2)
        + 2.0 * mu_c * eps(u_input)
    )


# ==================================================================== #
# 5. BORDEN INITIAL CRACK THROUGH THE HISTORY FIELD H0                #
# ==================================================================== #

def project_borden_initial_history(msh, V_H_local, H_old_local):
    """Kalthoff notch is an actual mesh slit; there is NO imposed history seed."""
    H_old_local.x.array[:] = 0.0
    H_old_local.x.scatter_forward()



# ==================================================================== #
# 6. VARIATIONAL FORMS + EXPLICIT OPERATORS                            #
# ==================================================================== #

def create_model_operators(
    msh, facet_tags_local,
    V_u_local, V_d_local, V_H_local,
    u_old_local, v_old_local, a_old_local,
    u_new_local, v_new_local, a_new_local,
    d_local, d_old_local, H_local, H_old_local,
):
    """Build forms/solvers/vectors for the current mesh."""

    dx_local = ufl.Measure("dx", domain=msh)
    ds_local = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags_local)

    # ----- Trials/tests -----
    u_trial_local = ufl.TrialFunction(V_u_local)
    w_test_local = ufl.TestFunction(V_u_local)
    d_trial_local = ufl.TrialFunction(V_d_local)
    d_test_local = ufl.TestFunction(V_d_local)
    H_trial_local = ufl.TrialFunction(V_H_local)
    H_test_local = ufl.TestFunction(V_H_local)

    # ----- History field: H = max(H_old, psi_plus(u_new)) -----
    H_expr = ufl.max_value(H_old_local, psi_plus(u_new_local))
    a_H = H_test_local * H_trial_local * dx_local
    L_H = H_test_local * H_expr * dx_local

    problem_H_local = petsc.LinearProblem(
        a_H,
        L_H,
        bcs=[],
        u=H_local,
        petsc_options_prefix="history",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    )

    # ----- AT2 phase field, NO viscosity -----
    a_d = (
        Gc_c * (
            d_test_local * d_trial_local / ell_c
            + ell_c * ufl.inner(ufl.grad(d_test_local), ufl.grad(d_trial_local))
        )
        + 2.0 * H_local * d_test_local * d_trial_local
    ) * dx_local

    L_d = (2.0 * d_test_local * H_local) * dx_local

    problem_d_local = petsc.LinearProblem(
        a_d,
        L_d,
        bcs=[],
        u=d_local,
        petsc_options_prefix="phasefield",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    )

    # ----- Row-sum lumped mass (from main_exp.py) -----
    mass_form = fem.form(ro_c * ufl.dot(w_test_local, u_trial_local) * dx_local)
    M = fem.petsc.assemble_matrix(mass_form)
    M.assemble()
    m_lumped_local = M.createVecLeft()
    M.getRowSum(m_lumped_local)
    M.destroy()

    if np.min(np.real(m_lumped_local.array)) <= 0.0:
        raise ValueError("Row-sum lumping produced a non-positive mass entry.")

    # ----- Undamaged linear K only for explicit stability estimation -----
    K_reference_form = fem.form(
        ufl.inner(eps(w_test_local), sigma_0(u_trial_local)) * dx_local
    )
    K_reference = fem.petsc.assemble_matrix(K_reference_form)
    K_reference.assemble()

    # ----- Kalthoff: NO applied traction. Impact is a Dirichlet velocity. -----
    force_form = fem.form(
        ufl.dot(w_test_local, body_force_c) * dx_local
    )
    F_ext_local = fem.petsc.assemble_vector(force_form)
    F_ext_local.ghostUpdate(
        addv=PETSc.InsertMode.ADD_VALUES,
        mode=PETSc.ScatterMode.REVERSE,
    )

    # ----- Nonlinear damaged internal-force vector -----
    Pi_internal = psi_elastic(u_new_local, d_local) * dx_local
    R_internal = ufl.derivative(Pi_internal, u_new_local, w_test_local)
    internal_force_form = fem.form(R_internal)

    # ----- Scalar output forms -----
    elastic_energy_form = fem.form(psi_elastic(u_new_local, d_local) * dx_local)
    fracture_energy_form = fem.form(
        0.5 * Gc_c * (
            d_local ** 2 / ell_c
            + ell_c * ufl.inner(ufl.grad(d_local), ufl.grad(d_local))
        ) * dx_local
    )
    kinetic_energy_form = fem.form(
        0.5 * ro_c * ufl.dot(v_new_local, v_new_local) * dx_local
    )
    top_uy_integral_form = fem.form(u_new_local[1] * ds_local(top_tag))
    bottom_uy_integral_form = fem.form(u_new_local[1] * ds_local(bottom_tag))
    # Velocity impact: external work is accumulated from the impact reaction.
    # The old traction-work form is retained as a zero-body-force placeholder.
    external_work_form = fem.form(ufl.dot(body_force_c, u_new_local) * dx_local)
    impact_ux_integral_form = fem.form(u_new_local[0] * ds_local(impact_tag))

    return {
        "dx": dx_local,
        "ds": ds_local,
        "problem_H": problem_H_local,
        "problem_d": problem_d_local,
        "m_lumped": m_lumped_local,
        "K_reference": K_reference,
        "F_ext": F_ext_local,
        "internal_force_form": internal_force_form,
        "elastic_energy_form": elastic_energy_form,
        "fracture_energy_form": fracture_energy_form,
        "kinetic_energy_form": kinetic_energy_form,
        "top_uy_integral_form": top_uy_integral_form,
        "bottom_uy_integral_form": bottom_uy_integral_form,
        "external_work_form": external_work_form,
        "impact_ux_integral_form": impact_ux_integral_form,
    }


def release_model_operators(operators_local):
    """Release resources attached to a mesh that has just been replaced."""
    if not operators_local:
        return

    # These PETSc objects are created explicitly by this script and therefore
    # are safe to destroy explicitly.  LinearProblem releases its own internal
    # KSP/Mat/Vec objects when its references are dropped below.
    for object_key in ("m_lumped", "K_reference", "F_ext"):
        petsc_object = operators_local.get(object_key)
        if petsc_object is not None:
            try:
                petsc_object.destroy()
            except PETSc.Error:
                pass

    operators_local.clear()
    gc.collect()


def assemble_internal_force(operators):
    f_int = fem.petsc.assemble_vector(operators["internal_force_form"])
    f_int.ghostUpdate(
        addv=PETSc.InsertMode.ADD_VALUES,
        mode=PETSc.ScatterMode.REVERSE,
    )
    return f_int


def assemble_global_scalar(form):
    local_value = fem.assemble_scalar(form)
    return float(
        mpi_allreduce_scalar(float(np.real(local_value)), MPI.SUM)
    )


def explicit_stability_limit(msh, K_reference, m_lumped_local):
    """
    Keep the exact eigenvalue logic from main_exp.py in serial.
    In MPI, fall back to a conservative wave-speed CFL estimate because
    SciPy eigsh is not a distributed eigensolver.
    """
    local_cells = np.arange(
        msh.topology.index_map(msh.topology.dim).size_local,
        dtype=np.int32,
    )
    local_hmin = float(np.min(msh.h(msh.topology.dim, local_cells))) if local_cells.size else np.inf
    global_hmin = float(mpi_allreduce_scalar(local_hmin, MPI.MIN))

    if comm.size == 1:
        row_offsets, column_indices, stiffness_values = K_reference.getValuesCSR()
        K_scipy = csr_matrix(
            (stiffness_values, column_indices, row_offsets),
            shape=K_reference.getSize(),
        )
        m_values = np.asarray(np.real(m_lumped_local.array), dtype=float)
        D_inverse_sqrt = diags(1.0 / np.sqrt(m_values))
        dynamic_matrix = D_inverse_sqrt @ K_scipy @ D_inverse_sqrt
        dynamic_matrix = 0.5 * (dynamic_matrix + dynamic_matrix.getH())
        lambda_max = float(np.real(eigsh(
            dynamic_matrix,
            k=1,
            which="LA",
            return_eigenvectors=False,
            tol=1.0e-8,
        )[0]))
        omega_max = np.sqrt(lambda_max)
        dt_critical = omega_critical / omega_max
        stable_dt_limit = stability_safety * dt_critical
        stability_method = "generalized_eigenvalue"
    else:
        # Conservative explicit estimate based on the fastest reported Borden wave.
        dt_critical = (omega_critical / 2.0) * global_hmin / vd_reference
        stable_dt_limit = stability_safety * dt_critical
        omega_max = 2.0 * vd_reference / global_hmin  # heuristic; no eigenvalues in MPI
        lambda_max = omega_max ** 2
        stability_method = "MPI_wave_speed_CFL"

    return lambda_max, omega_max, dt_critical, stable_dt_limit, global_hmin, stability_method


# ==================================================================== #
# 7. ADAPTIVE MESH HELPERS (based on Mohammad's existing functions)   #
# ==================================================================== #

def create_DG0(expression, V0, name):
    """Interpolate into the existing DG0 history space."""
    result = fem.Function(V0, name=name)
    expression_DG0 = fem.Expression(expression, V0.element.interpolation_points)
    result.interpolate(expression_DG0)
    result.x.scatter_forward()
    return result


def mark_cells_for_refinement(msh, u_input, d_input, H_input, H_previous=None, tip_position=None):
    tdim_local = msh.topology.dim
    number_local_cells = msh.topology.index_map(tdim_local).size_local
    local_cells = np.arange(number_local_cells, dtype=np.int32)

    # H already lives in a DG0 space on this mesh.  Reusing that space keeps
    # the numerical interpolation identical while avoiding two new IndexMaps
    # and their MPI communicators at every adaptive check.
    V0 = H_input.function_space

    d_cell = create_DG0(d_input, V0, "damage_cell")
    damage_cell_local = np.real(d_cell.x.array[:number_local_cells])

    energy_cell = create_DG0(psi_plus(u_input), V0, "positive_energy")
    energy_cell_local = np.real(energy_cell.x.array[:number_local_cells])

    local_max_energy = float(np.max(energy_cell_local)) if energy_cell_local.size else 0.0
    global_max_energy = float(
        mpi_allreduce_scalar(local_max_energy, MPI.MAX)
    )
    energy_marker = np.zeros(number_local_cells, dtype=bool)
    if global_max_energy > 0.0:
        energy_marker = energy_cell_local > adaptive_energy * global_max_energy

    history_marker = np.zeros(number_local_cells, dtype=bool)
    if H_previous is not None:
        history_increment = np.maximum(
            np.real(H_input.x.array[:number_local_cells])
            - np.real(H_previous.x.array[:number_local_cells]),
            0.0,
        )
        local_max_history_increment = (
            float(np.max(history_increment)) if history_increment.size else 0.0
        )
        global_max_history_increment = float(
            mpi_allreduce_scalar(local_max_history_increment, MPI.MAX)
        )
        if global_max_history_increment > 0.0:
            history_marker = (
                history_increment
                > adaptive_alpha_history * global_max_history_increment
            )

    active_damage_zone = damage_cell_local < adaptive_damage_upper
    damage_marker = (
        (damage_cell_local > adaptive_damage_threshold)
        & active_damage_zone
    )

    # -------------------------------------------------------------- #
    # Keep the ORIGINAL refinement logic, but localize ONLY the
    # predictive (history & energy) part to the neighborhood of the
    # existing phase-field crack.
    #
    # damage_marker remains completely unchanged and unrestricted.
    # -------------------------------------------------------------- #

    predictive_marker = history_marker & energy_marker

    crack_seed_marker = (
        damage_cell_local > adaptive_crack_seed_threshold
    )

    cell_midpoints = mesh.compute_midpoints(
        msh,
        tdim_local,
        local_cells,
    )

    local_crack_seed_centroids = cell_midpoints[
        crack_seed_marker
    ]

    global_crack_seed_centroids = mpi_allgather_float_rows(
        local_crack_seed_centroids,
        cell_midpoints.shape[1],
    )

    near_existing_crack = np.zeros(
        number_local_cells,
        dtype=bool,
    )

    if global_crack_seed_centroids.size:
        crack_tree = cKDTree(
            global_crack_seed_centroids
        )

        nearest_crack_distance, _ = crack_tree.query(
            cell_midpoints,
            k=1,
        )

        near_existing_crack = (
            nearest_crack_distance
            <= adaptive_crack_neighborhood_radius
        )

    predictive_marker &= near_existing_crack

    marker = (
        damage_marker
        | predictive_marker
    ) & active_damage_zone

    cell_size = msh.h(tdim_local, local_cells)
    size_condition = cell_size > adaptive_target_h * (1.0 + 1.0e-12)
    marker &= size_condition

    # Refine only the existing damage/energy/history markers near the
    # topology-validated notch-connected crack front. In particular, do NOT
    # fall back to "farthest damaged cell"; that followed disconnected damage.
    if tip_position is None or not np.all(np.isfinite(tip_position)):
        front_x, front_y = notch_tip_x, notch_tip_y
    else:
        front_x, front_y = map(float, tip_position)

    distances_to_front = np.hypot(cell_midpoints[:, 0] - front_x,
                                   cell_midpoints[:, 1] - front_y)
    marker &= distances_to_front <= (amr_front_radius + 0.5 * cell_size)
    return local_cells[marker]


def mark_initial_notch_tip_cells(msh):
    """One-time resolution around a geometrical sharp crack tip (not online AMR)."""
    tdim_local = msh.topology.dim
    cells = np.arange(msh.topology.index_map(tdim_local).size_local, dtype=np.int32)
    mid = mesh.compute_midpoints(msh, tdim_local, cells)
    h = msh.h(tdim_local, cells)
    distance = np.hypot(mid[:, 0] - notch_tip_x, mid[:, 1] - notch_tip_y)
    return cells[(distance <= initial_tip_refinement_radius + 0.5*h)
                 & (h > adaptive_target_h * (1.0 + 1e-12))]


def refine_marked_cells(msh, marked_cells, need_parent=False):
    """Refine; optionally retain true parent-cell IDs for notch-safe transfer.

    The geometric notch has duplicate coordinates on disconnected faces.
    Spatial searches alone cannot identify which side a node belongs to.
    """
    tdim_local = msh.topology.dim
    edge_dim = 1
    msh.topology.create_entities(edge_dim)
    msh.topology.create_connectivity(tdim_local, edge_dim)
    marked_edges = mesh.compute_incident_entities(
        msh.topology,
        np.asarray(marked_cells, dtype=np.int32),
        tdim_local,
        edge_dim,
    )
    marked_edges = np.unique(marked_edges).astype(np.int32)
    # The code is tested for the DOLFINx API where refine returns
    # (new_mesh, parent_cell, parent_facet), as in the supplied version.
    refined, parent_cell, _ = mesh.refine(
        msh, marked_edges, option=mesh.RefinementOption.parent_cell
    )
    if need_parent:
        if parent_cell is None or len(parent_cell) == 0:
            raise RuntimeError("DOLFINx did not return parent cell IDs")
        return refined, np.asarray(parent_cell, dtype=np.int32)
    return refined


def _cell_dofs(space, ncell, dofs_per_cell):
    """Handle both ndarray and AdjacencyList DOLFINx representations."""
    table = space.dofmap.list
    flat = table.array if hasattr(table, "array") else table
    flat = np.asarray(flat, dtype=np.int32)
    if flat.size < ncell * dofs_per_cell:
        raise ValueError("Unexpected finite-element cell-to-DOF connectivity")
    return flat.reshape((-1, dofs_per_cell))[:ncell]


def validate_and_repair_parent_cells(old_scalar_space, new_scalar_space, parent_cells):
    """Validate the DOLFINx refinement map against triangle geometry.

    A geometrical slit has two independent faces at coincident coordinates.
    Therefore, using nearest *nodes* to transfer fields would be unsafe.
    Check that ALL vertices of every child triangle lie in its supplied
    parent triangle. If the supplied parent index disagrees with geometry,
    search for the UNIQUE old triangle containing the entire child triangle.
    Raise (with diagnostics) if no unique parent exists -- never transfer
    arbitrary values across the notch faces.

    This only checks/corrects the transfer map; it does not change the
    refined mesh, marking criteria, HHT scheme or constitutive model.
    """
    if comm.size != 1:
        raise RuntimeError("Parent-map validation currently supports -n 1 only")

    old_mesh = old_scalar_space.mesh
    new_mesh = new_scalar_space.mesh
    nold = old_mesh.topology.index_map(old_mesh.topology.dim).size_local
    nnew = new_mesh.topology.index_map(new_mesh.topology.dim).size_local
    parents = np.asarray(parent_cells, dtype=np.int32).reshape(-1).copy()
    if parents.size < nnew:
        raise RuntimeError(f"Incomplete parent map: {parents.size} entries for {nnew} child cells")
    parents = parents[:nnew]
    if np.any(parents < 0) or np.any(parents >= nold):
        raise RuntimeError("DOLFINx parent map references invalid old-cell indices")

    old_dofs = _cell_dofs(old_scalar_space, nold, 3)
    new_dofs = _cell_dofs(new_scalar_space, nnew, 3)
    old_coords = old_scalar_space.tabulate_dof_coordinates()[old_dofs, :2].copy()
    new_coords = new_scalar_space.tabulate_dof_coordinates()[new_dofs, :2].copy()

    def weights_for_parents(pids, child_xyz):
        pa = old_coords[pids, 0, :]
        pb = old_coords[pids, 1, :]
        pc = old_coords[pids, 2, :]
        ab = pb-pa
        ac = pc-pa
        det = ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0]
        if np.any(np.abs(det) < 1.0e-25):
            raise RuntimeError("Degenerate old parent triangle")
        ap = child_xyz-pa[:, None, :]
        w1 = (ap[:, :, 0]*ac[:, None, 1]-ap[:, :, 1]*ac[:, None, 0])/det[:, None]
        w2 = (ab[:, None, 0]*ap[:, :, 1]-ab[:, None, 1]*ap[:, :, 0])/det[:, None]
        return np.stack((1.0-w1-w2, w1, w2), axis=2)

    weights = weights_for_parents(parents, new_coords)
    tolerance = 1e-7  # dimensionless barycentric tolerance; ~0.1 pm at h=1um
    invalid = np.flatnonzero(
        (np.min(weights, axis=(1, 2)) < -tolerance)
        | (np.max(weights, axis=(1, 2)) > 1.0+tolerance)
    )
    if not invalid.size:
        return parents

    if rank == 0:
        print(f"WARNING: {invalid.size} / {nnew} DOLFINx parent-cell IDs "
              "do not geometrically contain their child; validating replacements", flush=True)

    old_min = np.min(old_coords, axis=1)
    old_max = np.max(old_coords, axis=1)
    # A tiny *absolute* length tolerance for the geometrical box search.
    # Use bounding boxes, not nearest vertices, to avoid choosing the wrong
    # coincident face of the initial slit.
    length_tol = 1e-11
    repaired = 0
    for child in invalid:
        xyz = new_coords[child]
        lo = np.min(xyz, axis=0)
        hi = np.max(xyz, axis=0)
        cand = np.flatnonzero(
            np.all(old_min <= lo + length_tol, axis=1)
            & np.all(old_max >= hi - length_tol, axis=1)
        )
        if not cand.size:
            raise RuntimeError(
                f"Child {child} has no geometrically eligible parent triangle; "
                f"old parent={parents[child]}, child coordinates={xyz.tolist()}"
            )
        candidate_coords = np.broadcast_to(xyz, (cand.size, 3, 2))
        cw = weights_for_parents(cand, candidate_coords)
        inside = (
            (np.min(cw, axis=(1, 2)) >= -tolerance)
            & (np.max(cw, axis=(1, 2)) <= 1.0+tolerance)
        )
        valid = cand[inside]
        if valid.size != 1:
            raise RuntimeError(
                f"Cannot transfer child cell {child} without risking a wrong "
                f"notch-face assignment: {valid.size} geometrically valid old "
                f"parents, supplied parent={parents[child]}, "
                f"child coordinates={xyz.tolist()}. "
                "No transfer was performed."
            )
        parents[child] = valid[0]
        repaired += 1

    assert repaired == invalid.size
    check = weights_for_parents(parents, new_coords)
    if np.min(check) < -tolerance or np.max(check) > 1.0+tolerance:
        raise RuntimeError("Geometrical parent-map validation failed after repair")
    if rank == 0:
        print(f"AMR transfer parent-map validated: corrected {repaired} child-cell "
              "parent IDs by full-triangle containment (slit-safe)", flush=True)
    return parents


def transfer_field_to_new_mesh(old_field, new_space, parent_cells):
    """Exact nested-mesh P1/DG0 transfer using the actual parent triangle.

    Do NOT use nearest-cell interpolation across a geometric slit, as two
    unconnected crack-face nodes can have identical spatial coordinates.
    For vector P1, interpolate the parent triangle's nodal field using its
    barycentric coordinates. For DG0 copy the parent-cell value directly.
    No crack-face field averaging is performed.

    This deliberate implementation supports the serial (-n 1) workflow.
    """
    if comm.size != 1:
        raise RuntimeError(
            "Notch-safe parent-cell interpolation presently requires mpirun -n 1"
        )
    old_space = old_field.function_space
    new_field = fem.Function(new_space, name=old_field.name)
    old_tdim = old_space.mesh.topology.dim
    new_tdim = new_space.mesh.topology.dim
    if old_tdim != 2 or new_tdim != 2:
        raise ValueError("Parent-cell interpolation requires a 2D triangular mesh")
    n_old = old_space.mesh.topology.index_map(old_tdim).size_local
    n_new = new_space.mesh.topology.index_map(new_tdim).size_local
    parent_cells = np.asarray(parent_cells, dtype=np.int32).reshape(-1)
    if len(parent_cells) < n_new:
        raise ValueError("Incomplete parent-cell mapping")
    parents = parent_cells[:n_new]
    if np.any(parents < 0) or np.any(parents >= n_old):
        raise ValueError("Invalid parent-cell mapping (possible repartitioning)")

    old_bs = int(old_space.dofmap.index_map_bs)
    new_bs = int(new_space.dofmap.index_map_bs)
    if old_bs != new_bs:
        raise ValueError("Transfer block-size mismatch")
    old_data = old_field.x.array.reshape((-1, old_bs))
    new_data = new_field.x.array.reshape((-1, new_bs))

    old_basis_per_cell = len(old_space.dofmap.cell_dofs(0))
    if old_basis_per_cell == 1:
        old_dofs = _cell_dofs(old_space, n_old, 1)
        new_dofs = _cell_dofs(new_space, n_new, 1)
        new_data[new_dofs[:, 0], :] = old_data[old_dofs[parents, 0], :]
    else:
        if old_basis_per_cell != 3:
            raise NotImplementedError("Only P1 and DG0 field transfer supported")
        old_dofs = _cell_dofs(old_space, n_old, 3)
        new_dofs = _cell_dofs(new_space, n_new, 3)
        pold = old_space.tabulate_dof_coordinates()[old_dofs[parents], :2]
        pnew = new_space.tabulate_dof_coordinates()[new_dofs, :2]
        a = pold[:, 0, :]
        b = pold[:, 1, :]
        c = pold[:, 2, :]
        ab = b - a
        ac = c - a
        ap = pnew - a[:, None, :]
        det = ab[:, 0]*ac[:, 1] - ab[:, 1]*ac[:, 0]
        if np.any(np.abs(det) < 1e-25):
            raise ValueError("Degenerate parent triangle during remesh transfer")
        w1 = (ap[:, :, 0]*ac[:, None, 1]
              - ap[:, :, 1]*ac[:, None, 0])/det[:, None]
        w2 = (ab[:, None, 0]*ap[:, :, 1]
              - ab[:, None, 1]*ap[:, :, 0])/det[:, None]
        w0 = 1.0 - w1 - w2
        weights = np.stack((w0, w1, w2), axis=2)
        if np.min(weights) < -1e-7 or np.max(weights) > 1.0000001:
            raise RuntimeError(
                "Transferred field P1 geometry differs from the already "
                "validated scalar parent map: "
                f"min barycentric={np.min(weights):.6e}, "
                f"max barycentric={np.max(weights):.6e}"
            )
        parent_values = old_data[old_dofs[parents]]
        child_values = np.einsum("nkj,njb->nkb", weights, parent_values)
        # A new shared P1 DOF appears in multiple child cells. Average only
        # contributions belonging to the *same topological DOF*; duplicated
        # notch-face nodes have distinct IDs and are NEVER mixed.
        flat_dofs = new_dofs.ravel()
        sums = np.zeros_like(new_data)
        counts = np.zeros(new_data.shape[0], dtype=np.int32)
        np.add.at(sums, flat_dofs, child_values.reshape(-1, new_bs))
        np.add.at(counts, flat_dofs, 1)
        present = counts > 0
        new_data[present, :] = sums[present, :] / counts[present, None]
        if np.any(~present):
            raise RuntimeError("New P1 DOFs were left unassigned in field transfer")
    new_field.x.scatter_forward()
    return new_field


# Cache the edge-connected cell graph until the mesh is replaced. Cache only
# adjacency arrays, not old meshes/solvers, so their MPI objects can be freed.
_front_graph_mesh_id = None
_front_graph = None


def notch_connected_front(msh, damage, V_d_local):
    """Locate the active damage COMPONENT connected to the original notch.

    Cell adjacency uses actual shared edges, not equality of coordinates.
    Hence the two opposing faces of a zero-width open notch do not connect
    artificially. A detached high-damage region cannot become the AMR tip.
    No preferred crack direction is prescribed.
    """
    global _front_graph_mesh_id, _front_graph
    if comm.size != 1:
        raise RuntimeError("Notch-connected crack-front tracker requires -n 1")
    tdim_local = msh.topology.dim
    ncell = msh.topology.index_map(tdim_local).size_local
    if ncell == 0:
        return (notch_tip_x, notch_tip_y), 0, 0.0
    cell_ids = _cell_dofs(V_d_local, ncell, 3)
    nodal_damage = np.real(damage.x.array[cell_ids])
    active = np.max(nodal_damage, axis=1) >= connected_front_damage_level
    if not np.any(active):
        return (notch_tip_x, notch_tip_y), 0, 0.0

    # Build a static, facet-sharing graph once per remeshed topology.
    if _front_graph_mesh_id is not msh:
        from scipy.sparse import csr_matrix
        fdim_local = tdim_local - 1
        msh.topology.create_entities(fdim_local)
        msh.topology.create_connectivity(fdim_local, tdim_local)
        facets = msh.topology.connectivity(fdim_local, tdim_local)
        offsets = np.asarray(facets.offsets)
        conn = np.asarray(facets.array)
        pair_facets = np.flatnonzero(np.diff(offsets) == 2)
        left = conn[offsets[pair_facets]]
        right = conn[offsets[pair_facets] + 1]
        ok = ((left < ncell) & (right < ncell))
        left, right = left[ok], right[ok]
        row = np.concatenate((left, right))
        col = np.concatenate((right, left))
        _front_graph = csr_matrix(
            (np.ones(len(row), dtype=np.int8), (row, col)),
            shape=(ncell, ncell),
        )
        _front_graph_mesh_id = msh

    cells = np.flatnonzero(active)
    mid = mesh.compute_midpoints(msh, tdim_local,
                                 np.arange(ncell, dtype=np.int32))[:, :2]
    from_tip = np.hypot(mid[:, 0] - notch_tip_x,
                        mid[:, 1] - notch_tip_y)
    h = msh.h(tdim_local, np.arange(ncell, dtype=np.int32))
    seeded = cells[from_tip[cells] <= connected_front_seed_radius + 0.5*h[cells]]
    if seeded.size == 0:
        return (notch_tip_x, notch_tip_y), 0, 0.0
    seed = seeded[np.argmin(from_tip[seeded])]
    graph = _front_graph[cells, :][:, cells]
    _, labels = connected_components(graph, directed=False)
    selected = cells[labels == labels[np.searchsorted(cells, seed)]]

    # Choose from the connected damaged cells, not from all contour points.
    # A high-damage contour alone may not exist at the start of propagation.
    eligible = selected[
        (mid[selected, 0] >= notch_tip_x - 1.0*ell)
        & (mid[selected, 1] >= notch_tip_y - 1.0*ell)
    ]
    if not eligible.size:
        return (notch_tip_x, notch_tip_y), len(selected), 0.0

    # Compute the d=0.75 iso-line on cells of this connected component.
    xyz = V_d_local.tabulate_dof_coordinates()[cell_ids[eligible], :2]
    vals = nodal_damage[eligible]
    contour = []
    for i, j in ((0,1), (1,2), (2,0)):
        vi = vals[:, i] - crack_tip_damage_iso
        vj = vals[:, j] - crack_tip_damage_iso
        crosses = (vi * vj < 0.0)
        if np.any(crosses):
            t = -vi[crosses] / (vj[crosses] - vi[crosses])
            contour.append(xyz[crosses, i, :] + t[:, None]*
                           (xyz[crosses, j, :] - xyz[crosses, i, :]))
    if contour:
        candidates = np.vstack(contour)
        candidates = candidates[
            (candidates[:, 0] >= notch_tip_x - 1.0*ell)
            & (candidates[:, 1] >= notch_tip_y - 1.0*ell)]
    else:
        candidates = np.empty((0, 2))
    if not len(candidates):
        # Use only >= d0.5 CONNECTED cells, never a detached farthest blob.
        candidates = mid[eligible]
    radial = np.hypot(candidates[:, 0] - notch_tip_x,
                      candidates[:, 1] - notch_tip_y)
    best = int(np.argmax(radial))
    return tuple(map(float, candidates[best])), len(selected), float(radial[best])


# ==================================================================== #
# 8. CSV OUTPUT / CRACK-TIP TRACKING                                  #
# ==================================================================== #

def save_damage_snapshot_csv(current_time, msh, V_d_local, d_input):
    """Save x,y,d,c at owned P1 dofs; one CSV per snapshot time."""
    number_owned = V_d_local.dofmap.index_map.size_local
    coords = V_d_local.tabulate_dof_coordinates()[:number_owned, :2]
    dvals = np.real(d_input.x.array[:number_owned])
    local_data = np.column_stack((coords[:, 0], coords[:, 1], dvals, 1.0 - dvals))
    gathered = comm.gather(local_data, root=0)

    if rank == 0:
        all_data = np.vstack(gathered) if gathered else np.empty((0, 4))
        order = np.lexsort((all_data[:, 1], all_data[:, 0])) if all_data.size else []
        if all_data.size:
            all_data = all_data[order]
        time_us = current_time * 1.0e6
        file_name = damage_csv_directory / f"damage_{time_us:09.3f}us.csv"
        np.savetxt(
            file_name,
            all_data,
            delimiter=",",
            header="x_m,y_m,d,c",
            comments="",
            fmt="%.16e",
        )


def crack_tip_from_iso(msh, V_d_local, d_input, threshold):
    """Only report a notch-connected crack; no global max-y false tip.

    For consistency, use the same connectivity-checked component as AMR.
    The d=0.75 contour is used when present, with a connected d>=0.50
    cell-based fallback before a fully developed contour appears.
    """
    tip, n_connected, extension = notch_connected_front(msh, d_input, V_d_local)
    if n_connected == 0 or extension < 0.5*ell:
        return (np.nan,) * 6
    tx, ty = tip
    return (tx, ty, tx, ty, np.nan, np.nan)


def current_global_outputs(operators, current_time, dt_value, previous_tip_x, previous_tip_y=np.nan):
    Ee = assemble_global_scalar(operators["elastic_energy_form"])
    Ed = assemble_global_scalar(operators["fracture_energy_form"])
    Ek = assemble_global_scalar(operators["kinetic_energy_form"])
    Wext = cumulative_external_work

    # Retain original CSV names, but the measured quantity is now impact motion.
    opening_displacement = (
        assemble_global_scalar(operators["impact_ux_integral_form"]) / initial_crack_y
    )
    applied_force_per_thickness = last_impact_reaction

    (
        tip_x, tip_y,
        upper_tip_x, upper_tip_y,
        lower_tip_x, lower_tip_y,
    ) = crack_tip_from_iso(domain, V_d, d, crack_tip_damage_iso)

    if np.isfinite(tip_y) and np.isfinite(previous_tip_y) and dt_value > 0.0:
        # Kalthoff crack is oblique; report its 2D incremental tip speed.
        crack_tip_velocity = np.hypot(tip_x - previous_tip_x,
                                      tip_y - previous_tip_y) / dt_value
    else:
        crack_tip_velocity = 0.0

    return {
        "time": current_time,
        "dt": dt_value,
        "elastic_energy": Ee,
        "fracture_energy": Ed,
        "kinetic_energy": Ek,
        "external_work": Wext,
        "opening_displacement": opening_displacement,
        "applied_force_per_thickness": applied_force_per_thickness,
        "tip_x": tip_x,
        "tip_y": tip_y,
        "upper_tip_x": upper_tip_x,
        "upper_tip_y": upper_tip_y,
        "lower_tip_x": lower_tip_x,
        "lower_tip_y": lower_tip_y,
        "crack_tip_velocity": crack_tip_velocity,
        "crack_angle_deg": (np.degrees(np.arctan2(tip_y-notch_tip_y,
                                                     tip_x-notch_tip_x))
                            if np.isfinite(tip_x) and np.isfinite(tip_y)
                            and tip_y > notch_tip_y else np.nan),
    }


# ==================================================================== #
# 9. INITIAL CRACK EQUILIBRATION + OPTIONAL INITIAL ADAPTIVITY        #
# ==================================================================== #

facet_tags = create_boundary_meshtags(domain)
operators = create_model_operators(
    domain, facet_tags,
    V_u, V_d, V_H,
    u_old, v_old, a_old,
    u_new, v_new, a_new,
    d, d_old, H, H_old,
)

# Start at rest with exact initial prescribed kinematic state.
for fn in (u_old, v_old, a_old, u_new, v_new, a_new):
    fn.x.array[:] = 0.0
    fn.x.scatter_forward()
enforce_kinematic_state(u_old, v_old, a_old, 0.0)
enforce_kinematic_state(u_new, v_new, a_new, 0.0)

# The Kalthoff pre-notch is a slit in the MESH; H0=0, d0=0.
project_borden_initial_history(domain, V_H, H_old)
H.x.array[:] = H_old.x.array
H.x.scatter_forward()
operators["problem_d"].solve()
d.x.scatter_forward()
d_old.x.array[:] = d.x.array
d_old.x.scatter_forward()

# Resolve the initial diffuse crack adaptively before t=0 dynamics.
if adaptive_mesh:
    for initial_cycle in range(max_initial_refinement_cycles):
        marked_cells = mark_initial_notch_tip_cells(domain)
        number_marked_global = int(
            mpi_allreduce_scalar(marked_cells.size, MPI.SUM)
        )
        if number_marked_global == 0:
            break

        old_domain = domain
        old_operators = operators
        new_domain = refine_marked_cells(domain, marked_cells)
        V_u_new, V_d_new, V_H_new = create_functionspaces(new_domain)

        # Mechanical state is zero initially.  Re-create it exactly on new mesh.
        (
            u_old_new, v_old_new, a_old_new,
            u_new_new, v_new_new, a_new_new,
            d_new, d_old_new, H_new, H_old_new,
        ) = create_state_functions(V_u_new, V_d_new, V_H_new)

        # Rebind mesh-dependent constants before constructing UFL forms.
        domain = new_domain
        V_u, V_d, V_H = V_u_new, V_d_new, V_H_new
        (
            u_old, v_old, a_old,
            u_new, v_new, a_new,
            d, d_old, H, H_old,
        ) = (
            u_old_new, v_old_new, a_old_new,
            u_new_new, v_new_new, a_new_new,
            d_new, d_old_new, H_new, H_old_new,
        )

        (
            lmbda_c, mu_c, Gc_c, ell_c, k_residual_c, ro_c,
            body_force_c, t_top_c, t_bottom_c,
        ) = create_constants(domain)

        impact_dofs, symmetry_dofs = find_kinematic_dofs(domain, V_u)
        facet_tags = create_boundary_meshtags(domain)
        operators = create_model_operators(
            domain, facet_tags,
            V_u, V_d, V_H,
            u_old, v_old, a_old,
            u_new, v_new, a_new,
            d, d_old, H, H_old,
        )

        project_borden_initial_history(domain, V_H, H_old)
        enforce_kinematic_state(u_old, v_old, a_old, 0.0)
        enforce_kinematic_state(u_new, v_new, a_new, 0.0)
        H.x.array[:] = H_old.x.array
        H.x.scatter_forward()
        operators["problem_d"].solve()
        d.x.scatter_forward()
        d_old.x.array[:] = d.x.array
        d_old.x.scatter_forward()

        if rank == 0:
            print(
                f"initial NOTCH-TIP refinement cycle {initial_cycle + 1}: "
                f"marked_cells={number_marked_global}",
                flush=True,
            )

        release_model_operators(old_operators)
        del old_operators, old_domain
        gc.collect()


# ==================================================================== #
# 10. INITIAL EXPLICIT STABILITY / ACCELERATION                       #
# ==================================================================== #

(
    lambda_max, omega_max, dt_critical, stable_dt_limit,
    current_hmin, stability_method,
) = explicit_stability_limit(domain, operators["K_reference"], operators["m_lumped"])

dt_value = accuracy_time_fraction * min(dt_user_max, stable_dt_limit)

if rank == 0:
    print("Borden AT2 explicit model, integrator:", integrator_mode)
    print("alpha_hht, alpha_f, beta, gamma:", alpha_hht, alpha_f, beta, gamma)
    print("Omega_critical:", omega_critical)
    print("damage step controller:", damage_step_control)
    print("lambda =", lmbda)
    print("mu =", mu)
    print("ell =", ell)
    print("adaptive target h =", adaptive_target_h)
    print("stability method =", stability_method)
    print("omega_max =", omega_max)
    print("critical time step =", dt_critical)
    print("safe time-step limit =", stable_dt_limit)
    print("selected initial time step =", dt_value)
    print("current h_min =", current_hmin)

# Put current initial state into the 'new' functions because output forms use them.
u_new.x.array[:] = u_old.x.array
v_new.x.array[:] = v_old.x.array
d.x.array[:] = d_old.x.array
H.x.array[:] = H_old.x.array
for fn in (u_new, v_new, d, H):
    fn.x.scatter_forward()

# Initial acceleration: M_L a0 = F_ext - f_int(u0,d0)
f_int = assemble_internal_force(operators)
rhs = operators["F_ext"].copy()
rhs.axpy(-1.0, f_int)
a_old.x.petsc_vec.pointwiseDivide(rhs, operators["m_lumped"])
a_old.x.scatter_forward()
enforce_kinematic_state(u_old, v_old, a_old, 0.0)
# At velocity ramp start, displacement/velocity are zero; acceleration is prescribed.
last_impact_reaction = boundary_reaction_x(f_int, a_old, operators)
cumulative_external_work = 0.0
f_int.destroy()
rhs.destroy()


# ==================================================================== #
# 11. TIME LOOP: CONTROLLED HHT + HISTORY + AT2 PHASE FIELD       #
# ==================================================================== #

program_start = time.perf_counter()

results = []
current_time = 0.0
step = 0
next_snapshot_time = 0.0
previous_tip_x = np.nan
previous_tip_y = np.nan
initial_fracture_energy = None

# Initial output at t=0.
initial_out = current_global_outputs(operators, current_time, 0.0, previous_tip_x, previous_tip_y)
initial_fracture_energy = initial_out["fracture_energy"]
initial_out["fracture_energy_increment"] = 0.0
results.append(initial_out)
previous_tip_x = initial_out["tip_x"]
previous_tip_y = initial_out["tip_y"]
save_damage_snapshot_csv(current_time, domain, V_d, d)
next_snapshot_time += damage_snapshot_interval

# Diagnostics are exported without changing the existing benchmark CSV columns.
step_diagnostics = []
# Online mesh changes are checked on a physical-time schedule, not every
# ~1 ns HHT step. This is separate from time integration and does not change dt.
next_amr_check_time = 0.0

while current_time < total_time - 1.0e-16:
    step += 1
    dt_step = min(dt_value, total_time - current_time)

    # Single trial only: one lumped-mass mechanical correction and one
    # history/AT2 phase-field solve. No damage-triggered retry.
    for trial in range(max_damage_step_retries + 1):
        if integrator_mode == "NEWMARK_ORIGINAL":
            # Unaltered working order from borden_at2_explicit_adaptive.py.
            u_new.x.array[:] = (
                u_old.x.array + dt_step * v_old.x.array
                + 0.5 * dt_step**2 * a_old.x.array
            )
            u_new.x.scatter_forward()
            enforce_trial_displacement(u_new, current_time, current_time+dt_step, 1.0)
            operators["problem_H"].solve()
            H.x.scatter_forward()
            operators["problem_d"].solve()
            d.x.scatter_forward()

            f_int = assemble_internal_force(operators)
            rhs = operators["F_ext"].copy()
            rhs.axpy(-1.0, f_int)
            a_new.x.petsc_vec.pointwiseDivide(rhs, operators["m_lumped"])
            a_new.x.scatter_forward()
            v_new.x.array[:] = (
                v_old.x.array
                + dt_step * ((1.0 - gamma) * a_old.x.array + gamma * a_new.x.array)
            )
            v_new.x.scatter_forward()
            enforce_kinematic_state(u_new, v_new, a_new, current_time+dt_step)
        else:
            # HHT or NEWMARK_MECH_FIRST: same mechanical-first staggered order.
            # Borden 2012, Section 3.3.2, equations (68)-(83).
            u_predict = (
                u_old.x.array + dt_step * v_old.x.array
                + (0.5 - beta) * dt_step**2 * a_old.x.array
            )
            v_predict = (
                v_old.x.array + (1.0 - gamma) * dt_step * a_old.x.array
            )

            # Fix OLD damage for the entire mechanical update.
            d.x.array[:] = d_old.x.array
            d.x.scatter_forward()

            # Trial acceleration a^(0) = 0, so residual uses weighted predictor.
            # For Newmark mechanics-first, alpha_f = 1 and beta = 0.
            u_new.x.array[:] = (
                (1.0 - alpha_f) * u_old.x.array + alpha_f * u_predict
            )
            u_new.x.scatter_forward()
            enforce_trial_displacement(u_new, current_time, current_time+dt_step, alpha_f)

            # ONE mechanical corrector with the LUMPED mass; C = 0.
            f_int = assemble_internal_force(operators)
            rhs = operators["F_ext"].copy()
            rhs.axpy(-1.0, f_int)
            a_new.x.petsc_vec.pointwiseDivide(rhs, operators["m_lumped"])
            a_new.x.scatter_forward()

            # Newmark kinematics with correct HHT beta and gamma.
            u_new.x.array[:] = u_predict + beta * dt_step**2 * a_new.x.array
            v_new.x.array[:] = v_predict + gamma * dt_step * a_new.x.array
            u_new.x.scatter_forward()
            v_new.x.scatter_forward()
            enforce_kinematic_state(u_new, v_new, a_new, current_time+dt_step)

            # Mechanics FIRST, phase-field SECOND: no extra mechanical corrector.
            operators["problem_H"].solve()
            H.x.scatter_forward()
            operators["problem_d"].solve()
            d.x.scatter_forward()

        # Global maximum positive nodal damage increment for this trial.
        local_owned = V_d.dofmap.index_map.size_local * V_d.dofmap.index_map_bs
        if local_owned:
            local_damage_increment = float(np.max(np.maximum(
                np.real(d.x.array[:local_owned] - d_old.x.array[:local_owned]),
                0.0,
            )))
        else:
            local_damage_increment = 0.0
        max_damage_increment = float(mpi_allreduce_scalar(local_damage_increment, MPI.MAX))

        rejected = (
            damage_step_control
            and max_damage_increment > max_damage_increase_per_step
            and trial < max_damage_step_retries
        )
        candidate_reaction = boundary_reaction_x(f_int, a_new, operators)
        f_int.destroy()
        rhs.destroy()
        if rejected:
            dt_step *= 0.5
            continue
        if (damage_step_control and max_damage_increment > max_damage_increase_per_step
                and rank == 0):
            print(f"WARNING: damage increment {max_damage_increment:.4g} above target "
                  f"after {trial} retries at t={current_time*1e6:.4f} us", flush=True)
        break

    # No damage-based dt shrinkage or retries. The time step is still updated
    # when the mesh changes using the eigenvalue-based stability condition.
    # Displacement-controlled external work, trapezoidal reaction integration.
    # Reaction is evaluated from the explicit HHT internal force and lumped inertia.
    du_impact = impact_displacement(current_time+dt_step) - impact_displacement(current_time)
    cumulative_external_work += 0.5 * (last_impact_reaction + candidate_reaction) * du_impact
    last_impact_reaction = candidate_reaction
    current_time += dt_step

    # -------------------------------------------------------------- #
    # F. Scalar results for direct Borden comparison                 #
    # -------------------------------------------------------------- #
    out = current_global_outputs(operators, current_time, dt_step, previous_tip_x, previous_tip_y)
    out["fracture_energy_increment"] = out["fracture_energy"] - initial_fracture_energy
    step_diagnostics.append((
        current_time, dt_step, float(trial), max_damage_increment,
        out["crack_angle_deg"],
        last_impact_reaction,
    ))
    results.append(out)
    previous_tip_x = out["tip_x"]
    previous_tip_y = out["tip_y"]

    # Full crack-growth snapshots in CSV, not only at 80 us.
    while current_time + 0.5 * dt_step >= next_snapshot_time and next_snapshot_time <= total_time + 1e-16:
        save_damage_snapshot_csv(current_time, domain, V_d, d)
        next_snapshot_time += damage_snapshot_interval

    # -------------------------------------------------------------- #
    # G. Decide adaptive refinement BEFORE overwriting H_old         #
    # -------------------------------------------------------------- #
    marked_cells = np.empty(0, dtype=np.int32)
    perform_amr_check = (
        adaptive_mesh and step % adaptive_check_every == 0
        and current_time + 1.0e-15 >= next_amr_check_time
    )
    if perform_amr_check:
        tip_pos, connected_cell_count, front_extension = notch_connected_front(
            domain, d, V_d
        )
        marked_cells = mark_cells_for_refinement(
            domain, u_new, d, H, H_old, tip_position=tip_pos
        )
        if rank == 0 and marked_cells.size:
            print(f"front connected_cells={connected_cell_count}, "
                  f"front=({tip_pos[0]:.6e},{tip_pos[1]:.6e}), "
                  f"extension={front_extension:.6e} m", flush=True)
        next_amr_check_time = current_time + amr_min_time_interval

    # -------------------------------------------------------------- #
    # H. Store current state for next time step                      #
    # -------------------------------------------------------------- #
    u_old.x.array[:] = u_new.x.array
    v_old.x.array[:] = v_new.x.array
    a_old.x.array[:] = a_new.x.array
    d_old.x.array[:] = d.x.array
    H_old.x.array[:] = H.x.array
    for fn in (u_old, v_old, a_old, d_old, H_old):
        fn.x.scatter_forward()

    # -------------------------------------------------------------- #
    # I. Adaptive refinement and state transfer                      #
    # -------------------------------------------------------------- #
    if perform_amr_check:
        for refine_cycle in range(max_refinement_cycles_per_check):
            number_marked_global = int(
                mpi_allreduce_scalar(marked_cells.size, MPI.SUM)
            )
            if number_marked_global == 0:
                break

            old_domain = domain
            old_operators = operators
            new_domain, parent_cells = refine_marked_cells(
                domain, marked_cells, need_parent=True
            )
            new_V_u, new_V_d, new_V_H = create_functionspaces(new_domain)

            # Check DOLFINx parent IDs against nested triangle geometry BEFORE
            # transferring P1 displacement/velocity/acceleration/damage or DG0
            # history. Both sides of the geometric notch must remain separate.
            parent_cells = validate_and_repair_parent_cells(
                V_d, new_V_d, parent_cells
            )

            # Transfer the latest time-n+1 state to the refined mesh.
            new_u_old = transfer_field_to_new_mesh(u_old, new_V_u, parent_cells)
            new_v_old = transfer_field_to_new_mesh(v_old, new_V_u, parent_cells)
            new_a_old = transfer_field_to_new_mesh(a_old, new_V_u, parent_cells)
            new_d_old = transfer_field_to_new_mesh(d_old, new_V_d, parent_cells)
            new_H_old = transfer_field_to_new_mesh(H_old, new_V_H, parent_cells)

            # Fresh current-step buffers on the new mesh.
            new_u_new = fem.Function(new_V_u, name="u_new")
            new_v_new = fem.Function(new_V_u, name="v_new")
            new_a_new = fem.Function(new_V_u, name="a_new")
            new_d = fem.Function(new_V_d, name="d")
            new_H = fem.Function(new_V_H, name="H")

            domain = new_domain
            V_u, V_d, V_H = new_V_u, new_V_d, new_V_H
            u_old, v_old, a_old = new_u_old, new_v_old, new_a_old
            u_new, v_new, a_new = new_u_new, new_v_new, new_a_new
            d_old, H_old = new_d_old, new_H_old
            d, H = new_d, new_H

            (
                lmbda_c, mu_c, Gc_c, ell_c, k_residual_c, ro_c,
                body_force_c, t_top_c, t_bottom_c,
            ) = create_constants(domain)

            impact_dofs, symmetry_dofs = find_kinematic_dofs(domain, V_u)
            facet_tags = create_boundary_meshtags(domain)
            operators = create_model_operators(
                domain, facet_tags,
                V_u, V_d, V_H,
                u_old, v_old, a_old,
                u_new, v_new, a_new,
                d, d_old, H, H_old,
            )

            # Put current state into current buffers for consistent forms.
            u_new.x.array[:] = u_old.x.array
            v_new.x.array[:] = v_old.x.array
            d.x.array[:] = d_old.x.array
            H.x.array[:] = H_old.x.array
            for fn in (u_new, v_new, d, H):
                fn.x.scatter_forward()

            enforce_kinematic_state(u_old, v_old, a_old, current_time)
            enforce_kinematic_state(u_new, v_new, a_new, current_time)

            # Recompute acceleration on the new mesh to restore dynamic balance.
            f_int_refined = assemble_internal_force(operators)
            rhs_refined = operators["F_ext"].copy()
            rhs_refined.axpy(-1.0, f_int_refined)
            a_old.x.petsc_vec.pointwiseDivide(rhs_refined, operators["m_lumped"])
            a_old.x.scatter_forward()
            enforce_kinematic_state(u_old, v_old, a_old, current_time)
            enforce_kinematic_state(u_new, v_new, a_new, current_time)
            # Update reaction in the new discretization; no displacement
            # is accumulated at the instant of remeshing.
            last_impact_reaction = boundary_reaction_x(f_int_refined, a_old, operators)
            f_int_refined.destroy()
            rhs_refined.destroy()

            # Re-evaluate explicit stability after every topology change.
            (
                lambda_max, omega_max, dt_critical, stable_dt_limit,
                current_hmin, stability_method,
            ) = explicit_stability_limit(
                domain, operators["K_reference"], operators["m_lumped"]
            )
            dt_value = min(dt_value, accuracy_time_fraction * min(dt_user_max, stable_dt_limit))

            if rank == 0:
                print(
                    f"adaptive: step={step}, cycle={refine_cycle + 1}, "
                    f"marked={number_marked_global}, hmin={current_hmin:.6e}, "
                    f"new_dt={dt_value:.6e}",
                    flush=True,
                )

            # Continue refining current active process zone if necessary.
            # No second refine cycle at the same time step in this variant.
            # A fresh crack-front marker is evaluated at the next AMR interval.

            # Do not retain references to previous meshes in the tracker.
            _front_graph_mesh_id = None
            _front_graph = None
            release_model_operators(old_operators)
            del old_operators, old_domain
            gc.collect()

    if rank == 0 and step % progress_every == 0:
        print(
            f"step={step:6d}, time={current_time*1e6:9.4f} us, "
            f"dt={dt_step:.3e} s, tip_x={out['tip_x']:.6e} m, "
            f"vtip={out['crack_tip_velocity']:.3f} m/s, "
            f"Ee={out['elastic_energy']:.6e} J/m, "
            f"Ed_inc={out['fracture_energy_increment']:.6e} J/m",
            flush=True,
        )


# ==================================================================== #
# 12. SAVE ALL REQUESTED SCALAR OUTPUTS AS CSV                        #
# ==================================================================== #

if rank == 0:
    np.savetxt(
        output_directory / "hht_step_diagnostics.csv",
        np.asarray(step_diagnostics, dtype=float).reshape((-1, 6)),
        delimiter=",",
        header=("time_s,dt_s,rejected_trials,max_damage_increment,"
                "kalthoff_crack_angle_deg,impact_reaction_N_per_m"),
        comments="",
        fmt="%.16e",
    )
    keys = [
        "time", "dt",
        "elastic_energy", "fracture_energy", "fracture_energy_increment",
        "kinetic_energy", "external_work",
        "opening_displacement", "applied_force_per_thickness",
        "tip_x", "tip_y",
        "upper_tip_x", "upper_tip_y",
        "lower_tip_x", "lower_tip_y",
        "crack_tip_velocity", "crack_angle_deg",
    ]

    results_table = np.array([[row[k] for k in keys] for row in results], dtype=float)
    np.savetxt(
        output_directory / "global_results.csv",
        results_table,
        delimiter=",",
        header=",".join(keys),
        comments="",
        fmt="%.16e",
    )

    # Separate CSVs make comparison/post-processing easier.
    energy_columns = [0, 2, 3, 4, 5, 6]
    np.savetxt(
        output_directory / "energy_history.csv",
        results_table[:, energy_columns],
        delimiter=",",
        header="time_s,elastic_energy_J_per_m,fracture_energy_J_per_m,fracture_energy_increment_J_per_m,kinetic_energy_J_per_m,external_work_J_per_m",
        comments="",
        fmt="%.16e",
    )

    crack_columns = [0, 9, 10, 11, 12, 13, 14, 15, 16]
    np.savetxt(
        output_directory / "crack_tip_history.csv",
        results_table[:, crack_columns],
        delimiter=",",
        header="time_s,tip_x_m,tip_y_m,legacy_upper_tip_x_m,legacy_upper_tip_y_m,legacy_lower_tip_x_m,legacy_lower_tip_y_m,vtip_m_per_s,crack_angle_deg",
        comments="",
        fmt="%.16e",
    )

    force_columns = [0, 7, 8]
    np.savetxt(
        output_directory / "force_displacement.csv",
        results_table[:, force_columns],
        delimiter=",",
        header="time_s,average_impact_displacement_m,impact_reaction_N_per_m",
        comments="",
        fmt="%.16e",
    )

    runtime = time.perf_counter() - program_start
    runtime_table = np.array([[
        runtime,
        step,
        dt_value,
        dt_critical,
        stable_dt_limit,
        omega_max,
        current_hmin,
        ell,
        adaptive_target_h,
    ]], dtype=float)
    np.savetxt(
        output_directory / "runtime_summary.csv",
        runtime_table,
        delimiter=",",
        header="runtime_s,number_of_steps,final_dt_s,dt_critical_s,stable_dt_limit_s,omega_max_rad_per_s,hmin_m,ell_m,adaptive_target_h_m",
        comments="",
        fmt="%.16e",
    )

    print("Simulation finished.")
    print("Results directory:", output_directory)
    print("Main scalar history: global_results.csv")
    print("Damage evolution: damage_snapshots_csv/*.csv")
