import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from common import (
    TrajectoryParams,
    Observation,
    solve_lqr,
    batch_inv_lqr,
    online_inv_lqr,
)

filename = "inv_lqr_data.npz"

try:
    res = np.load(filename)
except OSError:
    print("Serialized results not found, recomputing")

    # ============================================================
    # Setup
    # ============================================================

    dt = 0.5
    A_sys = jnp.array(
        [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float
    )  # System definition (px, py, vx, vy)
    B_sys = jnp.array([[0, 0], [0, 0], [dt, 0], [0, dt]], dtype=float)
    C_sys = jnp.array(
        [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float
    )  # observe position only
    Q_sys = jnp.diag(jnp.array([2.0, 3.0, 0.5, 0.5]))
    R_sys = jnp.eye(2)

    x_dim = 4
    N = 10
    num_obs = 10
    noise_std = 0.2
    eta_online = 1e2

    key = jax.random.PRNGKey(0)

    # Compute true LQR traj, noisy samples around it
    x0_eval = jnp.array([3.0, -2.0, 1.0, -0.5])
    x_true, lmda_true, u_true = solve_lqr(A_sys, B_sys, Q_sys, R_sys, x0_eval, N)

    observations = []
    for i in range(num_obs):
        key, subkey = jax.random.split(key)
        noise = jax.random.normal(subkey, (N - 1, C_sys.shape[0])) * noise_std
        obs = Observation(
            x_init=x0_eval,
            observations=x_true[1:] @ C_sys.T + noise,
        )
        observations.append(obs)

    # ============================================================
    # Inverse LQR
    # ============================================================

    print(f"True  Q:\n{Q_sys}\n")

    print("Running batch inverse LQR...")
    trajectories_batch = [
        TrajectoryParams(x=x_true[1:], lmda=lmda_true) for _ in range(num_obs)
    ]
    params_batch, _ = batch_inv_lqr(
        observations, trajectories_batch, C_sys, A_sys, B_sys, x_dim, N
    )
    Q_batch = params_batch.Q
    print(f"Batch Q:\n{Q_batch}\n")

    print("Running online inverse LQR...")
    trajectories_online = [
        TrajectoryParams(x=x_true[1:], lmda=lmda_true) for _ in range(num_obs)
    ]
    Q_history, _ = online_inv_lqr(
        observations, trajectories_online, C_sys, A_sys, B_sys, x_dim, N, eta_online
    )
    Q_online = Q_history[-1]

    print(f"Online Q:\n{Q_online}\n")

    # ============================================================
    # RMSE Calculation
    # ============================================================

    x_batch, _, _ = solve_lqr(A_sys, B_sys, Q_batch, R_sys, x0_eval, N)
    rmse_batch = float(jnp.sqrt(jnp.mean(jnp.square(x_batch - x_true))))
    print(f"RMSE (batch  vs true): {rmse_batch:.6f}")

    online_rmses = []
    for t, Q_t in enumerate(Q_history, 1):
        x_t, _, _ = solve_lqr(A_sys, B_sys, Q_t, R_sys, x0_eval, N)
        rmse_t = float(jnp.sqrt(jnp.mean(jnp.square(x_t - x_true))))
        online_rmses.append(rmse_t)
        print(f"  Round {t}/{num_obs}  RMSE={rmse_t:.6f}")

    x_online = x_t

    print(f"RMSE (online vs true): {online_rmses[-1]:.6f}")

    # ============================================================
    # Serialization
    # ============================================================

    res = {}
    res["observations"] = np.asarray([obs.observations for obs in observations])
    res["x0_eval"] = x0_eval
    res["x_true"] = x_true
    res["x_batch"] = x_batch
    res["x_online"] = x_online
    res["rmse_batch"] = rmse_batch
    res["online_rmses"] = online_rmses
    res["num_obs"] = num_obs

    with open(filename, "wb") as file:
        np.savez(file, **res)

# ============================================================
# Plotting
# ============================================================

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
    }
)

fig, ax = plt.subplots(figsize=(7, 4.5))

# True optimal
ax.plot(
    np.array(res["x_true"][:, 0]),
    np.array(res["x_true"][:, 1]),
    color="tab:blue",
    linewidth=2,
    linestyle="-",
    label=r"True System Cost",
)

# Batch inverse LQR
ax.plot(
    np.array(res["x_batch"][:, 0]),
    np.array(res["x_batch"][:, 1]),
    color="tab:green",
    linewidth=2,
    linestyle="--",
    label=r"Batch inv.\ LQR Cost",
)

# Online inverse LQR
ax.plot(
    np.array(res["x_online"][:, 0]),
    np.array(res["x_online"][:, 1]),
    color="tab:orange",
    linewidth=2,
    linestyle="--",
    label=r"Online inv.\ LQR cost",
)

# Noisy observations used in learning
for i, obs in enumerate(res["observations"]):
    pos_full = np.vstack([np.array(res["x0_eval"][:2]), obs])
    ax.plot(
        pos_full[:, 0],
        pos_full[:, 1],
        color="gray",
        alpha=0.5,
        linewidth=0.8,
        label=r"Noisy observations" if i == 0 else None,
    )

# Mark initial position
ax.plot(
    float(res["x0_eval"][0]),
    float(res["x0_eval"][1]),
    "ko",
    markersize=8,
    zorder=5,
    label="$x_0$",
)

ax.set_xlabel(r"$p_x$", fontsize=20)
ax.set_ylabel(r"$p_y$", fontsize=20)
ax.set_title(r"Optimal LQR Position Trajectories", fontsize=24)
ax.legend(loc="best", fontsize=14)
fig.tight_layout()
fig.savefig("compare_trajectories.svg")
plt.show()

fig2, ax2 = plt.subplots(figsize=(7, 3.5))
ax2.plot(
    range(1, res["num_obs"] + 1),
    res["online_rmses"],
    "o-",
    color="tab:orange",
    label=r"Online inv.\ LQR",
)
ax2.axhline(
    res["rmse_batch"],
    color="tab:green",
    linestyle="--",
    label=rf"Batch inv.\ LQR (${res['rmse_batch']:.4f}$)",
)
ax2.set_xlabel(r"Number of observations", fontsize=20)
ax2.set_ylabel(r"RMSE (state trajectory)", fontsize=20)
ax2.set_title(r"Inv.\ LQR Prediction Error", fontsize=24)
ax2.legend(loc="best", fontsize=14)
fig2.tight_layout()
fig2.savefig("online_convergence.svg")
plt.show()
