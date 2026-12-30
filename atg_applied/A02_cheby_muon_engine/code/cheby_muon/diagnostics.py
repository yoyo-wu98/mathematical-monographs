"""Same-step noise statistics and propagation through Nesterov momentum."""
import math
from dataclasses import dataclass

from .spectral_filter import _norm, _ramp


@dataclass(frozen=True)
class LayerStats:
    step: int
    route: str
    nu: float            # row noise SD of the Nesterov direction
    edge: float
    snr: float           # aggregate energy proxy, not a measured spike
    bbp: float
    bulk_fraction: float
    degree: int = 0
    crossed: bool = False
    amplitude: float = 0.0
    entry_variance: float = 0.
    source: str = "bulk"
    tau: float = 0.
    soft_weight: float = 0.
    mp_weight: float = 0.


def noise_stats(state, power, direction, beta, m, n, decay):
    """power = n times current entry variance; no differencing across steps."""
    if decay:
        power = decay * state.get("noise_power", power) + (1 - decay) * power
    state["noise_power"] = power
    old = state.get("buffer_variance", 0.)
    state["buffer_variance"] = beta**2 * old + (1 - beta)**2 * power
    nu = math.sqrt((1 - beta**2)**2 * power + beta**4 * old)
    a = float(_norm(direction)) / math.sqrt(m)
    if not math.isfinite(a + nu):
        raise FloatingPointError("nonfinite spectral input or running variance")
    frac = min(1., nu / a)**2 if a else 0.
    snr = math.sqrt(m * max(0., a*a - nu*nu)) / nu if nu else (math.inf if a else 0.)
    gamma = m / n
    return a, nu, nu * (1 + math.sqrt(gamma)), snr, gamma**0.25, frac


def weights(frac):
    """Disjoint shoulders ensure at most two kernels are active."""
    mp = _ramp(frac, .55, .9)
    soft = _ramp(frac, .02, .20) - mp
    return soft, mp
