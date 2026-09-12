"""Comparison metrics shared by binary-versus-continuous analyses."""
import numpy as np

def relative_l1_gap(time, reference, comparison, start_time=0.0, eps=1e-12):
    """Relative integrated absolute error with reference in denominator."""
    mask = time >= start_time
    if np.count_nonzero(mask) < 2:
        return 0.0
    t = time[mask]
    numerator = np.trapz(np.abs(reference[mask] - comparison[mask]), t)
    denominator = np.trapz(np.abs(reference[mask]), t)
    return float(numerator / max(denominator, eps))

def riae_by_larger_integral(time, first, second, start_time, eps_per_unit_time=1e-9):
    """RIAE (%) using the series with larger absolute integral as baseline."""
    mask = time >= start_time
    if np.count_nonzero(mask) < 2:
        mask[-2:] = True
    t = time[mask]
    a, b = first[mask], second[mask]
    integral_a = np.trapz(np.abs(a), t)
    integral_b = np.trapz(np.abs(b), t)
    numerator = np.trapz(np.abs(a - b), t)
    denominator = max(integral_a, integral_b, eps_per_unit_time * (t[-1] - t[0]))
    return 100.0 * numerator / denominator

def riae_to_minus_one(time, continuous, binary, start_time, eps_per_unit_time=1e-9):
    """RIAE (%) for mean opinion using distance to -1 in denominator."""
    mask = time >= start_time
    if np.count_nonzero(mask) < 2:
        mask[-2:] = True
    t = time[mask]
    a, b = continuous[mask], binary[mask]
    ia = np.trapz(np.abs(a + 1.0), t)
    ib = np.trapz(np.abs(b + 1.0), t)
    baseline = a if ia >= ib else b
    numerator = np.trapz(np.abs(a - b), t)
    denominator = np.trapz(np.abs(baseline + 1.0), t)
    denominator = max(denominator, eps_per_unit_time * (t[-1] - t[0]))
    return 100.0 * numerator / denominator
