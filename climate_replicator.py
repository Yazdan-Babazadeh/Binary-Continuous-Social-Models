"""Climate model coupled to a replicator-style mitigation distribution."""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from climate_core import climate_derivatives
from data_utils import load_emissions

@dataclass
class ClimateReplicatorResult:
    time: np.ndarray
    atmospheric_carbon: np.ndarray
    ocean_carbon: np.ndarray
    vegetation_carbon: np.ndarray
    soil_carbon: np.ndarray
    temperature: np.ndarray
    distribution: np.ndarray
    mitigation: np.ndarray

def simulate_climate_replicator(kappa, alpha_max, delta, beta_max, critical_temperature,
                                mode="continuous", emissions=None, simulation_time=500.0,
                                points=50_000):
    """Run binary (2-category) or continuous (100-category) replicator dynamics."""
    if mode not in {"binary", "continuous"}:
        raise ValueError("mode must be 'binary' or 'continuous'")
    emission_rate = load_emissions(start_offset=50) if emissions is None else np.asarray(emissions)
    n_categories = 2 if mode == "binary" else 100
    alpha = np.linspace(alpha_max, 0.0, n_categories)
    mitigation_utility = np.linspace(-1.0, beta_max, n_categories)
    mitigation_effort = np.linspace(0.0, 1.0, n_categories)
    x0 = np.zeros(n_categories)
    if mode == "binary":
        x0[:] = [35/36, 1/36]
    else:
        x0[0] = 0.95
        x0[1:] = 0.05 / (n_categories - 1)

    def climate_risk(temperature):
        return 2.0 / (1 + np.exp(-5.0 * (temperature - critical_temperature)))

    def rhs(time, state):
        atmospheric, ocean, vegetation, soil, temperature = state[:5]
        distribution = state[5:]
        if time < 216:
            dx = np.zeros_like(distribution)
        else:
            utility = -alpha + mitigation_utility * climate_risk(temperature) + delta * distribution
            dx = kappa * distribution * (utility - np.dot(distribution, utility))
        mitigation = np.dot(distribution, mitigation_effort)
        i = int(min(time, len(emission_rate) - 1))
        physical = climate_derivatives(
            atmospheric, ocean, vegetation, soil, temperature,
            emission_rate[i] * (1 - mitigation)
        )
        return np.concatenate((np.asarray(physical), dx))

    initial = np.concatenate((np.zeros(5), x0))
    sol = solve_ivp(rhs, (0, simulation_time), initial, method="BDF",
                    t_eval=np.linspace(0, simulation_time, points))
    distribution = sol.y[5:].T
    return ClimateReplicatorResult(
        sol.t, sol.y[0], sol.y[1], sol.y[2], sol.y[3], sol.y[4],
        distribution, distribution @ mitigation_effort
    )
