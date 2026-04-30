import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.flatten_util
import equinox as eqx
from jaxtyping import Float, Array

import numpy as np
from scipy.optimize import minimize, NonlinearConstraint


class TrajectoryParams(eqx.Module):
    x: Float[Array, "N-1 x_dim"]
    lmda: Float[Array, "N-1 x_dim"]


class InvLQRParams(eqx.Module):
    Q: Float[Array, "x_dim x_dim"]
    trajectories: list[TrajectoryParams]


class Observation(eqx.Module):
    x_init: Float[Array, " x_dim"]
    observations: Float[Array, "N-1 y_dim"]


def make_unravel(x_dim, N, num_obs):
    _, unravel = jax.flatten_util.ravel_pytree(
        InvLQRParams(
            Q=jnp.eye(x_dim),
            trajectories=[
                TrajectoryParams(jnp.zeros((N - 1, x_dim)), jnp.zeros((N - 1, x_dim)))
                for _ in range(num_obs)
            ],
        )
    )
    return unravel


def make_obj(observations: list[Observation], C_sys, unravel, eta=None):
    @jax.jit
    def obj_fun(params_ravelled):
        params = unravel(params_ravelled)
        total = 0.0
        for obs, traj in zip(observations, params.trajectories):
            obs_pred = jax.vmap(lambda x: C_sys @ x)(traj.x)
            total = total + jnp.sum(jnp.square(obs.observations - obs_pred))
        if eta is not None:
            eigvals = jnp.linalg.eigvalsh(params.Q)
            eigvals = eigvals / jnp.sum(eigvals)
            eps = 1e-6
            xlogx = jnp.where(
                eigvals > eps,
                eigvals * jnp.log(eigvals),
                eps * jnp.log(eps) + (jnp.log(eps) + 1.0) * (eigvals - eps),
            )
            total = total + (1.0 / eta) * jnp.sum(xlogx)
        return total

    obj_wrapper = lambda x: np.array(obj_fun(x))
    obj_grad = lambda x: np.array(jax.grad(obj_fun)(x))

    return obj_wrapper, obj_grad


def make_cons(observations: list[Observation], A_sys, B_sys, unravel):
    B_gram = B_sys @ B_sys.T
    x_dim = A_sys.shape[1]
    N = observations[0].observations.shape[0] + 1
    opt_cons_dim = 2 * (N - 1) * x_dim

    def make_opt_cons(i, obs):
        x_bar = obs.x_init

        @jax.jit
        def opt_cons_fun(params_ravelled):
            params = unravel(params_ravelled)
            traj = params.trajectories[i]

            state_init = traj.x[0] - A_sys @ x_bar + B_gram @ traj.lmda[0]
            state_dyn = jax.vmap(
                lambda x_next, x_curr, l_next: x_next - A_sys @ x_curr + B_gram @ l_next
            )(traj.x[1:], traj.x[:-1], traj.lmda[1:])
            costate_init = traj.lmda[-1]
            costate_dyn = jax.vmap(
                lambda l_curr, l_next, x_curr: (
                    l_curr - A_sys.T @ l_next - params.Q @ x_curr
                )
            )(traj.lmda[:-1], traj.lmda[1:], traj.x[:-1])

            return jnp.concatenate(
                [state_init, state_dyn.ravel(), costate_init, costate_dyn.ravel()]
            )

        opt_cons_wrapper = lambda x: np.array(opt_cons_fun(x))
        opt_cons_jac = lambda x: np.array(jax.jacrev(opt_cons_fun)(x))
        return NonlinearConstraint(
            opt_cons_wrapper,
            lb=jnp.zeros(opt_cons_dim),
            ub=jnp.zeros(opt_cons_dim),
            jac=opt_cons_jac,
        )

    def make_psd_cons():
        @jax.jit
        def psd_cons_fun(params_ravelled):
            params = unravel(params_ravelled)
            eigvals = jnp.linalg.eigvalsh(params.Q)
            return jnp.min(eigvals)

        psd_cons_wrapper = lambda x: np.array(psd_cons_fun(x))
        psd_cons_jac = lambda x: np.array(jax.jacrev(psd_cons_fun)(x))
        return NonlinearConstraint(
            psd_cons_wrapper,
            lb=0.0,
            ub=np.inf,
            jac=psd_cons_jac,
        )

    return [make_opt_cons(i, obs) for i, obs in enumerate(observations)] + [
        make_psd_cons()
    ]


def batch_inv_lqr(observations, trajectories, C_sys, A_sys, B_sys, x_dim, N):
    """Batch inverse LQR. Returns (optimized InvLQRParams, scipy result)."""
    num_obs = len(observations)
    params_0 = InvLQRParams(Q=np.eye(x_dim), trajectories=trajectories)
    unravel = make_unravel(x_dim, N, num_obs)
    obj, jac = make_obj(observations, C_sys, unravel)
    cons = make_cons(observations, A_sys, B_sys, unravel)
    x0_flat = np.array(jax.flatten_util.ravel_pytree(params_0)[0])

    result = minimize(
        fun=obj,
        x0=x0_flat,
        method="SLSQP",
        jac=jac,
        constraints=cons,
        options={"maxiter": 1000, "ftol": 1e-6, "disp": True},
    )
    return unravel(result.x), result


def online_inv_lqr(observations, trajectories, C_sys, A_sys, B_sys, x_dim, N, eta):
    """Online inverse LQR with FTRL + von Neumann entropy.

    Returns (Q_history, trajectories) where Q_history[i] is Q after i+1
    observations.  Mutates `trajectories` in place.
    """
    num_obs = len(observations)
    Q_history = []

    for t in range(1, num_obs + 1):
        current_obs = observations[:t]
        current_traj = trajectories[:t]
        params_init = InvLQRParams(Q=np.eye(x_dim), trajectories=current_traj)
        unravel = make_unravel(x_dim, N, t)
        obj, jac = make_obj(current_obs, C_sys, unravel, eta=eta)
        cons = make_cons(current_obs, A_sys, B_sys, unravel)
        x0_flat = np.array(jax.flatten_util.ravel_pytree(params_init)[0])

        result = minimize(
            fun=obj,
            x0=x0_flat,
            method="SLSQP",
            jac=jac,
            constraints=cons,
            options={"maxiter": 1000, "ftol": 1e-6},
        )
        params_opt = unravel(result.x)
        trajectories[:t] = params_opt.trajectories
        Q_history.append(params_opt.Q)

    return Q_history, trajectories


def solve_lqr(A, B, Q, R, x_init, N):
    # backwards iterate ARE
    P = jnp.zeros((N, A.shape[0], A.shape[0]))
    for t in range(N - 2, -1, -1):
        P = P.at[t].set(
            Q
            + A.T @ P[t + 1] @ A
            - A.T
            @ P[t + 1]
            @ B
            @ jnp.linalg.inv(R + B.T @ P[t + 1] @ B)
            @ B.T
            @ P[t + 1]
            @ A
        )

    # forward iterate state, costate, and control
    K = jnp.zeros((N - 1, B.shape[1], A.shape[0]))
    lmda = jnp.zeros((N - 1, A.shape[0]))
    u = jnp.zeros((N - 1, B.shape[1]))
    x = jnp.zeros((N, A.shape[0]))

    x = x.at[0].set(x_init)
    for t in range(N - 1):
        K = K.at[t].set(jnp.linalg.inv(R + B.T @ P[t + 1] @ B) @ B.T @ P[t + 1] @ A)
        u = u.at[t].set(-K[t] @ x[t])
        x = x.at[t + 1].set(A @ x[t] + B @ u[t])
        lmda = lmda.at[t].set(P[t + 1] @ x[t + 1])

    return x, lmda, u


def residual(obs: Observation, y_pred):
    return jnp.sum(jnp.square(obs.observations - y_pred))


def generate_observations(A, B, C, Q, R, N, num_obs, key, noise_std=0.3):
    x_dim = A.shape[0]
    observations = []
    x_opts = []
    lmda_opts = []
    for i in range(num_obs):
        key, subkey_x0, subkey_noise = jax.random.split(key, 3)
        x_init = jax.random.uniform(subkey_x0, (x_dim,), minval=-5.0, maxval=5.0)
        x_opt, lmda_opt, u_opt = solve_lqr(A, B, Q, R, x_init, N)
        obs = Observation(
            x_init=x_init,
            observations=x_opt[1:] @ C.T
            + jax.random.normal(subkey_noise, (N - 1, C.shape[0])) * noise_std,
        )
        observations.append(obs)
        x_opts.append(x_opt)
        lmda_opts.append(lmda_opt)

    return observations, x_opts, lmda_opts
