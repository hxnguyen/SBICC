import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ============================================================
# Learnable Sheaf Maps Demo for Sheaf-Based Intent-Centric Control
# ------------------------------------------------------------
# Nodes: C (Commander), S (Sensor), P (Planner), E (Effector)
# Local state x_v = (m_v, r_v) in R^2
# Edge interface spaces are scalar: Y_e = R
# Restriction maps are learnable row-vectors w_{v,e} in R^2 so that
#   rho_{v,e}(x_v) = w_{v,e}^T x_v
# This extends the earlier handcrafted demo by learning the sheaf maps
# from examples, then using them in a DDIL rollout.
# ============================================================

IDX = {
    "mC": 0, "rC": 1,
    "mS": 2, "rS": 3,
    "mP": 4, "rP": 5,
    "mE": 6, "rE": 7,
}
NODE_ORDER = ["C", "S", "P", "E"]
NODE_SLICE = {
    "C": slice(0, 2),
    "S": slice(2, 4),
    "P": slice(4, 6),
    "E": slice(6, 8),
}
EDGE_ORDER = [
    ("CS", ("C", "S")),
    ("CP", ("C", "P")),
    ("SP", ("S", "P")),
    ("PE", ("P", "E")),
]
ACTIVE_EDGE_NAMES = ["CS", "SP", "PE"]

# Nominal local target state (same as earlier example)
X_TARGET = np.array([2.0, 0.0,   2.0, 1.0,   3.0, 1.0,   0.0, 2.0])

# Local admissibility bounds (toy example)
BOUNDS = {
    IDX["rC"]: (0.0, 1.0),
    IDX["mS"]: (0.0, 3.5),
    IDX["rS"]: (0.0, 2.0),
    IDX["mP"]: (0.0, 4.5),
    IDX["rP"]: (0.0, 1.8),
    IDX["mE"]: (0.0, 4.0),
    IDX["rE"]: (0.0, 3.0),
}


def clamp_bounds(x):
    y = x.copy()
    for i, (lo, hi) in BOUNDS.items():
        y[i] = np.clip(y[i], lo, hi)
    return y


def project_commander(x, mC_fixed=2.0, rC_fixed=0.0):
    y = x.copy()
    y[IDX["mC"]] = mC_fixed
    y[IDX["rC"]] = rC_fixed
    return y


def maps_to_matrix(maps, active_edge_names=None):
    """
    Convert learned restriction maps to a coboundary-like matrix A such that
    residual = A x - b, where each row corresponds to one edge.
    maps: dict edge_name -> {'u': node_name, 'v': node_name, 'wu': np.array(2), 'wv': np.array(2)}
    We use the convention residual_e = rho_v(x_v) - rho_u(x_u) - b_e.
    """
    rows = []
    names = []
    for edge_name, (u, v) in EDGE_ORDER:
        if active_edge_names is not None and edge_name not in active_edge_names:
            continue
        row = np.zeros(8)
        row[NODE_SLICE[u]] -= maps[edge_name]["wu"]
        row[NODE_SLICE[v]] += maps[edge_name]["wv"]
        rows.append(row)
        names.append(edge_name)
    A = np.vstack(rows) if rows else np.zeros((0, 8))
    return A, names


def edge_prescription(x, maps, active_edge_names=None):
    A, names = maps_to_matrix(maps, active_edge_names=active_edge_names)
    return A @ x, names


def local_penalty_grad(x, center, lam=0.05):
    return lam * (x - center)


def rollout(x0, maps, b, active_edge_names=None, T=120, alpha=0.10, lam_state=0.05,
            mC_fixed=2.0, switch_time=None, b_after=None, active_after=None):
    x = project_commander(clamp_bounds(x0), mC_fixed=mC_fixed)
    xs, residuals, phases = [], [], []
    for t in range(T):
        if switch_time is not None and t >= switch_time:
            A, names = maps_to_matrix(maps, active_edge_names=active_after)
            bt = b_after
            phases.append(2)
        else:
            A, names = maps_to_matrix(maps, active_edge_names=active_edge_names)
            bt = b
            phases.append(1)
        r = A @ x - bt
        grad = A.T @ r + local_penalty_grad(x, X_TARGET, lam=lam_state)
        x = x - alpha * grad
        x = project_commander(clamp_bounds(x), mC_fixed=mC_fixed)
        xs.append(x.copy())
        residuals.append(r.copy())
    return np.array(xs), residuals, np.array(phases)


# ------------------------------------------------------------
# Ground-truth and initial sheaf maps
# ------------------------------------------------------------

# Initial handcrafted maps (the earlier example)
INIT_MAPS = {
    "CS": {"u": "C", "v": "S", "wu": np.array([1.0, 0.0]),  "wv": np.array([1.0, 0.0])},
    "CP": {"u": "C", "v": "P", "wu": np.array([1.0, 0.0]),  "wv": np.array([1.0, 0.0])},
    "SP": {"u": "S", "v": "P", "wu": np.array([1.0, 0.0]),  "wv": np.array([1.0, 0.0])},
    "PE": {"u": "P", "v": "E", "wu": np.array([1.0, -1.0]), "wv": np.array([0.0, 1.0])},
}

# Hidden / true maps from which training examples are generated
# We add small reserve couplings to make learning interesting.
TRUE_MAPS = {
    "CS": {"u": "C", "v": "S", "wu": np.array([1.00, 0.10]), "wv": np.array([1.00, 0.05])},
    "CP": {"u": "C", "v": "P", "wu": np.array([1.00, 0.10]), "wv": np.array([1.00, 0.10])},
    "SP": {"u": "S", "v": "P", "wu": np.array([1.00, 0.05]), "wv": np.array([1.00, 0.10])},
    "PE": {"u": "P", "v": "E", "wu": np.array([0.90, -1.10]), "wv": np.array([0.05, 1.00])},
}


def flatten_maps(maps):
    vals = []
    labels = []
    for edge_name, _ in EDGE_ORDER:
        for side in ["wu", "wv"]:
            for k in range(2):
                vals.append(float(maps[edge_name][side][k]))
                labels.append(f"{edge_name}.{side}[{k}]")
    return np.array(vals), labels


def unflatten_maps(theta):
    maps = {}
    idx = 0
    for edge_name, (u, v) in EDGE_ORDER:
        wu = np.array([theta[idx], theta[idx+1]], dtype=float)
        idx += 2
        wv = np.array([theta[idx], theta[idx+1]], dtype=float)
        idx += 2
        maps[edge_name] = {"u": u, "v": v, "wu": wu, "wv": wv}
    return maps


# ------------------------------------------------------------
# Synthetic supervision data for learning the sheaf maps
# ------------------------------------------------------------

def sample_training_states(n=40, seed=0):
    rng = np.random.default_rng(seed)
    X = []
    for _ in range(n):
        x = X_TARGET.copy()
        # Perturb sensor / planner / effector states within bounds
        x[IDX["mS"]] += rng.normal(0.0, 0.20)
        x[IDX["rS"]] += rng.normal(0.0, 0.20)
        x[IDX["mP"]] += rng.normal(0.0, 0.25)
        x[IDX["rP"]] += rng.normal(0.0, 0.20)
        x[IDX["mE"]] += rng.normal(0.0, 0.15)
        x[IDX["rE"]] += rng.normal(0.0, 0.20)
        x = project_commander(clamp_bounds(x), mC_fixed=2.0, rC_fixed=0.0)
        X.append(x)
    return np.array(X)


def make_supervision(states, true_maps, noise_std=0.01, seed=1):
    rng = np.random.default_rng(seed)
    B = []
    for x in states:
        b, names = edge_prescription(x, true_maps)
        b = b + noise_std * rng.standard_normal(len(b))
        B.append(b)
    return np.array(B), names


# ------------------------------------------------------------
# Learn the restriction maps by gradient descent
# ------------------------------------------------------------

def compute_loss_and_grad(theta, states, targets, prior_theta=None, reg=1e-3):
    maps = unflatten_maps(theta)
    A, edge_names = maps_to_matrix(maps)
    residuals = states @ A.T - targets  # shape [N, num_edges]
    loss_data = 0.5 * np.mean(np.sum(residuals**2, axis=1))
    grad = np.zeros_like(theta)

    # Manual gradient: for row r_e = w_v^T x_v - w_u^T x_u - b_e
    # dL/dw_v = mean(r_e x_v), dL/dw_u = mean(-r_e x_u)
    idx = 0
    for e_idx, (edge_name, (u, v)) in enumerate(EDGE_ORDER):
        r = residuals[:, e_idx]
        xu = states[:, NODE_SLICE[u]]
        xv = states[:, NODE_SLICE[v]]
        grad_wu = -np.mean(r[:, None] * xu, axis=0)
        grad_wv =  np.mean(r[:, None] * xv, axis=0)
        grad[idx:idx+2] = grad_wu
        idx += 2
        grad[idx:idx+2] = grad_wv
        idx += 2

    loss = loss_data
    if prior_theta is not None and reg > 0:
        diff = theta - prior_theta
        loss_reg = 0.5 * reg * np.sum(diff**2)
        grad += reg * diff
        loss += loss_reg
    return loss, grad, maps, residuals


def train_sheaf_maps(states, targets, init_maps, true_maps=None,
                     lr=0.20, epochs=220, reg=5e-3, live=True, seed=0):
    theta, labels = flatten_maps(init_maps)
    prior_theta = theta.copy()
    true_theta = flatten_maps(true_maps)[0] if true_maps is not None else None
    loss_hist = []
    param_hist = []

    fig = None
    if live:
        plt.ion()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for ep in range(epochs):
        loss, grad, maps, residuals = compute_loss_and_grad(
            theta, states, targets, prior_theta=prior_theta, reg=reg
        )
        theta = theta - lr * grad
        loss_hist.append(loss)
        param_hist.append(theta.copy())

        if live and (ep % 5 == 0 or ep == epochs - 1):
            ax1.cla()
            ax2.cla()
            ax1.plot(loss_hist, color='tab:blue')
            ax1.set_title('Training loss')
            ax1.set_xlabel('epoch')
            ax1.set_ylabel('loss')
            ax1.grid(True, alpha=0.3)

            x_idx = np.arange(len(theta))
            width = 0.35
            ax2.bar(x_idx - width/2, theta, width=width, label='learned', alpha=0.85)
            if true_theta is not None:
                ax2.bar(x_idx + width/2, true_theta, width=width, label='true', alpha=0.65)
            ax2.set_xticks(x_idx)
            ax2.set_xticklabels(labels, rotation=90, fontsize=8)
            ax2.set_title(f'Learned sheaf-map coefficients (epoch {ep})')
            ax2.grid(True, alpha=0.2)
            ax2.legend(loc='best')
            plt.tight_layout()
            plt.pause(0.001)

    if live:
        plt.ioff()
    return unflatten_maps(theta), np.array(loss_hist), np.array(param_hist), labels


# ------------------------------------------------------------
# Visual comparison of learned maps vs rollout behaviour
# ------------------------------------------------------------

def compare_rollouts(learned_maps, T=180, switch_time=90, seed=5):
    x0 = X_TARGET.copy() + np.array([0.0, 0.0, -1.1, -0.4, -1.8, 0.5, 0.0, -1.0])
    x0 = project_commander(clamp_bounds(x0), mC_fixed=2.0, rC_fixed=0.0)

    # Use a target interface prescription generated by the TRUE maps
    b_full, _ = edge_prescription(X_TARGET, TRUE_MAPS)
    b_active, _ = edge_prescription(X_TARGET, TRUE_MAPS, active_edge_names=ACTIVE_EDGE_NAMES)

    xs_init, rs_init, ph_init = rollout(
        x0, INIT_MAPS, b_full, active_edge_names=[e for e, _ in EDGE_ORDER],
        T=T, switch_time=switch_time, b_after=b_active, active_after=ACTIVE_EDGE_NAMES
    )
    xs_learn, rs_learn, ph_learn = rollout(
        x0, learned_maps, b_full, active_edge_names=[e for e, _ in EDGE_ORDER],
        T=T, switch_time=switch_time, b_after=b_active, active_after=ACTIVE_EDGE_NAMES
    )

    res_init = np.array([np.linalg.norm(r) for r in rs_init])
    res_learn = np.array([np.linalg.norm(r) for r in rs_learn])

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    t = np.arange(T)

    axes[0,0].plot(t, xs_init[:, IDX['mS']], label='init maps: m_S', color='tab:blue')
    axes[0,0].plot(t, xs_init[:, IDX['mP']], label='init maps: m_P', color='tab:orange')
    axes[0,0].plot(t, xs_init[:, IDX['rE']], label='init maps: r_E', color='tab:green')
    axes[0,0].axvline(switch_time, color='black', ls='--')
    axes[0,0].set_title('Rollout with initial handcrafted maps')
    axes[0,0].grid(True, alpha=0.3)
    axes[0,0].legend(loc='best')

    axes[0,1].plot(t, xs_learn[:, IDX['mS']], label='learned maps: m_S', color='tab:blue')
    axes[0,1].plot(t, xs_learn[:, IDX['mP']], label='learned maps: m_P', color='tab:orange')
    axes[0,1].plot(t, xs_learn[:, IDX['rE']], label='learned maps: r_E', color='tab:green')
    axes[0,1].axvline(switch_time, color='black', ls='--')
    axes[0,1].set_title('Rollout with learned sheaf maps')
    axes[0,1].grid(True, alpha=0.3)
    axes[0,1].legend(loc='best')

    axes[1,0].plot(t, res_init, color='crimson', label='initial maps')
    axes[1,0].plot(t, res_learn, color='purple', label='learned maps')
    axes[1,0].axvline(switch_time, color='black', ls='--')
    axes[1,0].set_title('Interface residual norm comparison')
    axes[1,0].set_xlabel('time step')
    axes[1,0].set_ylabel(r'$\|\delta x - b\|$')
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].legend(loc='best')

    theta_learn, labels = flatten_maps(learned_maps)
    theta_true, _ = flatten_maps(TRUE_MAPS)
    x_idx = np.arange(len(theta_true))
    width = 0.35
    axes[1,1].bar(x_idx - width/2, theta_true, width=width, label='true', alpha=0.7)
    axes[1,1].bar(x_idx + width/2, theta_learn, width=width, label='learned', alpha=0.7)
    axes[1,1].set_xticks(x_idx)
    axes[1,1].set_xticklabels(labels, rotation=90, fontsize=8)
    axes[1,1].set_title('True vs learned sheaf maps')
    axes[1,1].grid(True, alpha=0.2)
    axes[1,1].legend(loc='best')

    plt.tight_layout()
    plt.show()

    return (xs_init, res_init), (xs_learn, res_learn)


# ------------------------------------------------------------
# DDIL network animation using learned maps
# ------------------------------------------------------------

def animate_learned_ddil(learned_maps, T=180, switch_time=90, seed=5):
    x0 = X_TARGET.copy() + np.array([0.0, 0.0, -1.1, -0.4, -1.8, 0.5, 0.0, -1.0])
    x0 = project_commander(clamp_bounds(x0), mC_fixed=2.0, rC_fixed=0.0)
    b_full, _ = edge_prescription(X_TARGET, TRUE_MAPS)
    b_active, _ = edge_prescription(X_TARGET, TRUE_MAPS, active_edge_names=ACTIVE_EDGE_NAMES)

    xs, residuals, phases = rollout(
        x0, learned_maps, b_full, active_edge_names=[e for e, _ in EDGE_ORDER],
        T=T, switch_time=switch_time, b_after=b_active, active_after=ACTIVE_EDGE_NAMES
    )
    res_norm = np.array([np.linalg.norm(r) for r in residuals])

    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.0])
    ax_graph = fig.add_subplot(gs[:, 0])
    ax_state = fig.add_subplot(gs[0, 1])
    ax_res = fig.add_subplot(gs[1, 1])

    pos = {
        "C": np.array([0.0, 1.2]),
        "S": np.array([-1.0, 0.0]),
        "P": np.array([1.0, 0.0]),
        "E": np.array([2.2, -1.0]),
    }
    node_order = ["C", "S", "P", "E"]

    def get_active_edges(phase):
        if phase == 1:
            return [("C","S"), ("C","P"), ("S","P"), ("P","E")]
        else:
            return [("C","S"), ("S","P"), ("P","E")]

    def node_color(m):
        z = np.clip(m / 4.0, 0, 1)
        return (z, 0.2, 1-z)

    ax_graph.set_title("DDIL rollout with learned sheaf maps")
    ax_graph.set_xlim(-1.6, 2.8)
    ax_graph.set_ylim(-1.6, 1.8)
    ax_graph.set_aspect('equal')
    ax_graph.axis('off')

    edge_lines = []
    for _ in range(4):
        line, = ax_graph.plot([], [], lw=2.8, color='gray', alpha=0.8)
        edge_lines.append(line)

    node_scatter = ax_graph.scatter([], [], s=850, zorder=3)
    labels = {
        lab: ax_graph.text(*pos[lab], lab, color='white', ha='center', va='center',
                           fontsize=14, weight='bold')
        for lab in node_order
    }
    value_texts = {
        lab: ax_graph.text(pos[lab][0], pos[lab][1]-0.35, "", ha='center', va='center', fontsize=10)
        for lab in node_order
    }
    mode_text = ax_graph.text(
        -1.55, 1.55, "", fontsize=11,
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray')
    )

    t = np.arange(T)
    line_ms, = ax_state.plot([], [], label='m_S')
    line_mp, = ax_state.plot([], [], label='m_P')
    line_re, = ax_state.plot([], [], label='r_E')
    ax_state.axvline(switch_time, color='black', ls='--')
    ax_state.set_xlim(0, T)
    ax_state.set_ylim(-0.2, 4.2)
    ax_state.set_title('Selected state components')
    ax_state.grid(True, alpha=0.3)
    ax_state.legend(loc='best')

    line_res, = ax_res.plot([], [], color='crimson', lw=2)
    ax_res.axvline(switch_time, color='black', ls='--')
    ax_res.set_xlim(0, T)
    ax_res.set_ylim(0, max(0.6, 1.1 * np.max(res_norm)))
    ax_res.set_title('Interface residual norm')
    ax_res.set_xlabel('time step')
    ax_res.set_ylabel(r'$\|\delta x - b\|$')
    ax_res.grid(True, alpha=0.3)

    all_edges = [("C","S"), ("C","P"), ("S","P"), ("P","E")]

    def update(frame):
        x = xs[frame]
        active = get_active_edges(phases[frame])

        for k, e in enumerate(all_edges):
            if e in active:
                p0, p1 = pos[e[0]], pos[e[1]]
                edge_lines[k].set_data([p0[0], p1[0]], [p0[1], p1[1]])
                if phases[frame] == 1 and e == ("C","P"):
                    edge_lines[k].set_color('tab:orange')
                else:
                    edge_lines[k].set_color('gray')
            else:
                edge_lines[k].set_data([], [])

        missions = [x[IDX['mC']], x[IDX['mS']], x[IDX['mP']], x[IDX['mE']]]
        node_scatter.set_offsets(np.array([pos[lab] for lab in node_order]))
        node_scatter.set_color([node_color(m) for m in missions])

        value_texts['C'].set_text(f"m={x[IDX['mC']]:.2f}, r={x[IDX['rC']]:.2f}")
        value_texts['S'].set_text(f"m={x[IDX['mS']]:.2f}, r={x[IDX['rS']]:.2f}")
        value_texts['P'].set_text(f"m={x[IDX['mP']]:.2f}, r={x[IDX['rP']]:.2f}")
        value_texts['E'].set_text(f"m={x[IDX['mE']]:.2f}, r={x[IDX['rE']]:.2f}")

        if phases[frame] == 1:
            mode_text.set_text('Phase 1: full graph with learned sheaf maps')
        else:
            mode_text.set_text('Phase 2: DDIL reconfiguration after losing edge C-P')

        line_ms.set_data(t[:frame+1], xs[:frame+1, IDX['mS']])
        line_mp.set_data(t[:frame+1], xs[:frame+1, IDX['mP']])
        line_re.set_data(t[:frame+1], xs[:frame+1, IDX['rE']])
        line_res.set_data(t[:frame+1], res_norm[:frame+1])

        return [*edge_lines, node_scatter, *value_texts.values(),
                mode_text, line_ms, line_mp, line_re, line_res]

    ani = FuncAnimation(fig, update, frames=T, interval=60, blit=False, repeat=False)
    plt.tight_layout()
    plt.show()
    return ani


if __name__ == '__main__':
    # 1) Generate supervision data from the hidden / true sheaf maps
    states = sample_training_states(n=60, seed=0)
    targets, edge_names = make_supervision(states, TRUE_MAPS, noise_std=0.01, seed=1)

    # 2) Learn the sheaf maps from examples
    learned_maps, loss_hist, param_hist, labels = train_sheaf_maps(
        states, targets, INIT_MAPS, true_maps=TRUE_MAPS,
        lr=0.15, epochs=220, reg=5e-3, live=True
    )

    # 3) Compare rollouts under initial vs learned maps
    compare_rollouts(learned_maps, T=180, switch_time=90, seed=5)

    # 4) Animate DDIL rollout with learned sheaf maps
    animate_learned_ddil(learned_maps, T=180, switch_time=90, seed=5)