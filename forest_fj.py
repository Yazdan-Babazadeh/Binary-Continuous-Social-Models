"""Forest model coupled to continuous or binary FJ-style opinions."""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

@dataclass
class ForestFJResult:
    time: np.ndarray
    forest_fraction: np.ndarray
    opinions: np.ndarray
    mean_opinion: np.ndarray

def stable_sigmoid(value):
    return 0.5 * (1.0 + np.tanh(0.5 * value))

def simulate_forest_fj(runaway_max, social_rate, sensitivity, lambda0,
                       critical_forest, growth_scale, loss_rate,
                       mode="continuous", social_feedback=0.01,
                       population=100, seed=None, social_on_time=400.0,
                       tolerance=1e-6, max_time=5000.0,
                       stop_on_forest_convergence=False):
    """Run the final/master forest-FJ implementation from plot 4."""
    if mode not in {"continuous", "binary"}:
        raise ValueError("mode must be 'continuous' or 'binary'")
    rng = np.random.default_rng(seed)
    susceptibility = np.clip(
        rng.normal(loc=lambda0, scale=np.sqrt(0.1), size=population), 0, 1
    )
    if mode == "binary":
        private = np.repeat([-1.0, 1.0], population // 2)
        rng.shuffle(private)
    else:
        private = np.zeros(population)

    def forest_derivative(state):
        forest = np.clip(state[0], 0.0, 1.0)
        opinions = state[1:1 + population]
        mean_opinion = (
            opinions.mean() if mode == "continuous"
            else np.where(opinions < 0, -1.0, 1.0).mean()
        )
        clipped = np.clip(forest, 1e-9, 1 - 1e-9)
        growth = growth_scale * stable_sigmoid(5.0 * (clipped / (1 - clipped)))
        return growth * forest * (1 - forest) - loss_rate * forest + social_feedback * mean_opinion

    def runaway(forest):
        forest = np.clip(forest, 0.0, 1.0)
        return -1.0 + runaway_max * stable_sigmoid(5.0 * (forest - critical_forest))

    def social_derivative(time, state):
        if time <= social_on_time:
            return np.zeros(population)
        opinions = state[1:1 + population]
        diff = opinions[None, :] - opinions[:, None]
        weights = np.exp(-np.abs(diff) / sensitivity)
        np.fill_diagonal(weights, 0.0)
        influence = np.sum(weights * diff, axis=1)
        return social_rate * (
            susceptibility * (influence + runaway(state[0]))
            + (1 - susceptibility) * (private - opinions)
        )

    def rhs(time, state):
        z = state.copy()
        opinions = np.clip(z[1:1 + population], -1.0, 1.0)
        z[1:1 + population] = opinions
        dx = social_derivative(time, z)
        dx[(opinions >= 1.0) & (dx > 0)] = 0.0
        dx[(opinions <= -1.0) & (dx < 0)] = 0.0
        return np.concatenate(([forest_derivative(z)], dx))

    initial = np.concatenate(([0.2], private))
    def event(time, state):
        if time < social_on_time + 50.0:
            return 1.0
        return abs(forest_derivative(state)) - tolerance
    event.terminal = True
    event.direction = -1.0
    t_eval = np.linspace(0.0, max_time, int(np.floor(max_time * 50)) + 1)
    sol = solve_ivp(
        rhs, (0.0, max_time), initial, method="BDF", t_eval=t_eval,
        events=(event,) if stop_on_forest_convergence else None
    )
    opinions = sol.y[1:].T
    mean_opinion = (
        opinions.mean(axis=1) if mode == "continuous"
        else np.where(opinions < 0, -1.0, 1.0).mean(axis=1)
    )
    return ForestFJResult(sol.t, sol.y[0], opinions, mean_opinion)
