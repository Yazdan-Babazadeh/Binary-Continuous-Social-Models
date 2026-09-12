"""Forest model coupled to a replicator social model."""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

@dataclass
class ForestReplicatorResult:
    time: np.ndarray
    forest_fraction: np.ndarray
    distribution: np.ndarray
    mean_belief: np.ndarray

def belief_values(n_categories):
    return -1 + 2 * np.arange(n_categories) / (n_categories - 1)

def simulate_forest_replicator(n_categories, social_learning, utility_strength,
                               loss_rate, social_feedback, growth_scale,
                               growth_steepness, growth_offset, social_on=True,
                               initial_forest=0.2, initial_distribution=None,
                               simulation_time=700.0, dt=0.1):
    """Integrate the final forest-replicator model."""
    if initial_distribution is None:
        initial_distribution = np.ones(n_categories) / n_categories
    initial_distribution = np.asarray(initial_distribution, dtype=float)
    initial_distribution /= initial_distribution.sum()
    m_values = belief_values(n_categories)

    def rhs(time, state):
        distribution = state[:n_categories]
        forest = state[n_categories]
        utilities = utility_strength * (2 * forest - 1) * m_values
        mean_utility = np.dot(distribution, utilities)
        mean_belief = np.dot(m_values, distribution)
        clipped = np.clip(forest, 1e-9, 1 - 1e-9)
        growth = growth_scale / (
            1 + np.exp(-growth_steepness * (clipped / (1 - clipped)) + growth_offset)
        )
        dx = social_learning * distribution * (utilities - mean_utility) if social_on else np.zeros_like(distribution)
        d_forest = growth * forest * (1 - forest) - loss_rate * forest - social_feedback * mean_belief
        return np.concatenate((dx, [d_forest]))

    initial = np.concatenate((initial_distribution, [initial_forest]))
    sol = solve_ivp(rhs, (0, simulation_time), initial, method="RK45",
                    t_eval=np.arange(0.0, simulation_time, dt))
    distribution = sol.y[:n_categories]
    return ForestReplicatorResult(
        sol.t, sol.y[n_categories], distribution.T, np.dot(m_values, distribution)
    )

def run_two_phase(n_categories, parameters, phase1_time=300.0,
                  phase2_time=400.0, initial_forest=0.2, dt=0.1):
    """Run social dynamics OFF first and ON second."""
    base = dict(
        n_categories=n_categories,
        social_learning=parameters["s"],
        utility_strength=parameters["r0"],
        loss_rate=parameters["v"],
        social_feedback=parameters["h"],
        growth_scale=parameters["c"],
        growth_steepness=parameters["k"],
        growth_offset=parameters["b"],
        initial_forest=initial_forest,
        dt=dt,
    )
    first = simulate_forest_replicator(**base, social_on=False, simulation_time=phase1_time)
    second = simulate_forest_replicator(
        **base, social_on=True, simulation_time=phase2_time,
        initial_forest=first.forest_fraction[-1],
        initial_distribution=first.distribution[-1],
    )
    return ForestReplicatorResult(
        np.concatenate((first.time, phase1_time + second.time)),
        np.concatenate((first.forest_fraction, second.forest_fraction)),
        np.vstack((first.distribution, second.distribution)),
        np.concatenate((first.mean_belief, second.mean_belief)),
    )
