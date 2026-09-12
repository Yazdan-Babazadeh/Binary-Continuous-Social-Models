"""Climate model coupled to continuous or binary FJ-style social dynamics."""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from climate_core import climate_derivatives
from data_utils import load_emissions
from parameters import CLIMATE_PARAMS

@dataclass
class ClimateFJResult:
    time: np.ndarray
    atmospheric_carbon: np.ndarray
    ocean_carbon: np.ndarray
    vegetation_carbon: np.ndarray
    soil_carbon: np.ndarray
    temperature: np.ndarray
    opinions: np.ndarray
    mean_opinion: np.ndarray

def simulate_climate_fj(runaway_max, private_offset, social_rate, runaway_steepness,
                        sensitivity, lambda0, collapse_temperature, mode="continuous",
                        seed=None, population=100, emissions=None,
                        simulation_time=500.0, points=50_000):
    """Run the final climate-FJ notebook implementation."""
    if mode not in {"continuous", "binary"}:
        raise ValueError("mode must be 'continuous' or 'binary'")
    rng = np.random.default_rng(seed)
    p = CLIMATE_PARAMS
    emission_rate = load_emissions(start_offset=100) if emissions is None else np.asarray(emissions)
    historical_end = 166
    susceptibility = np.clip(
        rng.normal(loc=lambda0, scale=np.sqrt(0.1), size=population), 0, 1
    )
    private_preference = -np.ones(population)

    def emissions_forcing(time):
        year = int(time)
        if year < historical_end:
            return emission_rate[year]
        elapsed = year - historical_end
        return (
            elapsed * p.future_emissions_max / (elapsed + p.future_emissions_saturation)
            + emission_rate[historical_end]
        )

    def runaway_driver(temperature):
        return -private_offset + runaway_max / (
            1 + np.exp(-runaway_steepness * (temperature - collapse_temperature))
        )

    def social_derivative(time, opinions, temperature):
        if time <= 216:
            return np.zeros(population)
        diff = opinions[None, :] - opinions[:, None]
        weights = np.exp(-np.abs(diff) / sensitivity)
        np.fill_diagonal(weights, 0.0)
        influence = np.sum(weights * diff, axis=1)
        return social_rate * (
            susceptibility * (influence + runaway_driver(temperature))
            + (1 - susceptibility) * (private_preference - opinions)
        )

    def rhs(time, state):
        z = state.copy()
        opinions = np.clip(z[5:5 + population], -1.0, 1.0)
        z[5:5 + population] = opinions
        dx = social_derivative(time, opinions, z[4])
        dx[(opinions >= 1.0) & (dx > 0)] = 0.0
        dx[(opinions <= -1.0) & (dx < 0)] = 0.0
        mean_opinion = (
            opinions.mean() if mode == "continuous"
            else np.where(opinions < 0, -1.0, 1.0).mean()
        )
        physical = climate_derivatives(
            z[0], z[1], z[2], z[3], z[4],
            emissions_forcing(time) * 0.5 * (1 - mean_opinion)
        )
        return np.concatenate((np.asarray(physical), dx))

    initial = np.concatenate((np.zeros(5), private_preference.copy()))
    sol = solve_ivp(rhs, (0, simulation_time), initial, method="BDF",
                    t_eval=np.linspace(0, simulation_time, points))
    opinions = sol.y[5:5 + population].T
    mean_opinion = (
        opinions.mean(axis=1) if mode == "continuous"
        else np.where(opinions < 0, -1.0, 1.0).mean(axis=1)
    )
    return ClimateFJResult(
        sol.t, sol.y[0], sol.y[1], sol.y[2], sol.y[3], sol.y[4],
        opinions, mean_opinion
    )
