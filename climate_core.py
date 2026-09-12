"""Shared carbon-cycle and temperature equations for the climate models."""
import numpy as np
from parameters import CLIMATE_PARAMS

def co2_partial_pressure(atmospheric_carbon, p=CLIMATE_PARAMS):
    return p.f_gtm * (atmospheric_carbon + p.atmospheric_carbon_0) / p.k_a

def photosynthesis(atmospheric_carbon, temperature, p=CLIMATE_PARAMS):
    pressure = co2_partial_pressure(atmospheric_carbon, p)
    co2_response = (pressure - p.k_c) / (p.k_m + pressure - p.k_c)
    temperature_response = ((15 + temperature) ** 2) * (25 - temperature) / 5625
    if pressure - p.k_c > 0 and -15 < temperature < 25:
        return p.k_p * p.vegetation_carbon_0 * p.k_mm * co2_response * temperature_response
    return 0.0

def vegetation_respiration(vegetation_carbon, temperature, p=CLIMATE_PARAMS):
    return p.k_r * vegetation_carbon * p.k_area * np.exp(
        -p.activation_energy / (p.gas_constant * (temperature + p.reference_temperature))
    )

def soil_respiration(temperature, soil_carbon, p=CLIMATE_PARAMS):
    return p.k_soil_respiration * soil_carbon * p.k_b * np.exp(
        -308.56 / (temperature + p.reference_temperature - 227.13)
    )

def litter_flux(vegetation_carbon, p=CLIMATE_PARAMS):
    return p.k_turnover * vegetation_carbon

def ocean_flux(atmospheric_carbon, ocean_carbon, p=CLIMATE_PARAMS):
    return p.ocean_flux_0 * p.ocean_mixing_fraction * (
        atmospheric_carbon
        - p.zeta * p.atmospheric_carbon_0 * ocean_carbon / p.ocean_carbon_0
    )

def optical_depth(atmospheric_carbon, temperature, p=CLIMATE_PARAMS):
    co2_term = 1.73 * co2_partial_pressure(atmospheric_carbon, p) ** 0.263
    water_vapor_term = 0.0126 * (
        p.relative_humidity * p.reference_pressure
        * np.exp(-p.latent_heat / (p.gas_constant * (temperature + p.reference_temperature)))
    ) ** 0.503
    return co2_term + water_vapor_term + 0.0231

def incoming_radiation(atmospheric_carbon, temperature, p=CLIMATE_PARAMS):
    return (1 - p.albedo) * p.solar_constant / 4 * (
        1 + 0.75 * optical_depth(atmospheric_carbon, temperature, p)
    )

def climate_derivatives(atmospheric_carbon, ocean_carbon, vegetation_carbon, soil_carbon,
                        temperature, emissions, p=CLIMATE_PARAMS):
    """Return derivatives of the five physical climate/carbon states."""
    photo = photosynthesis(atmospheric_carbon, temperature, p)
    veg_resp = vegetation_respiration(vegetation_carbon, temperature, p)
    soil_resp = soil_respiration(temperature, soil_carbon, p)
    ocean = ocean_flux(atmospheric_carbon, ocean_carbon, p)
    litter = litter_flux(vegetation_carbon, p)
    d_atmosphere = emissions - photo + veg_resp + soil_resp - ocean
    d_ocean = ocean
    d_vegetation = photo - veg_resp - litter
    d_soil = litter - soil_resp
    d_temperature = (
        p.earth_area / p.heat_capacity
        * (
            incoming_radiation(atmospheric_carbon, temperature, p)
            - p.stefan_boltzmann * (temperature + p.reference_temperature) ** 4
        ) * 3.14e7
    )
    return d_atmosphere, d_ocean, d_vegetation, d_soil, d_temperature
