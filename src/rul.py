"""End of life (EOL) and remaining useful life (RUL).

Definitions used in this project
--------------------------------
EOL threshold  : a capacity level below which the battery is considered worn
                 out.  Main choice: 1.4 Ah, the criterion documented by NASA
                 for this very dataset (30 % fade of the 2 Ah rated capacity).
                 Secondary choice: 80 % of the battery's own initial capacity,
                 a common convention in the literature.
Observed EOL   : the first measured cycle with capacity below the threshold.
                 Because capacity sometimes jumps back up after a rest
                 (regeneration), "first crossing" is the conservative choice.
                 If the threshold is never crossed, the EOL is "censored":
                 we only know it is later than the last measured cycle.
Predicted EOL  : the first cycle at which the model curve C0 * s(x) falls
                 below the threshold.
RUL            : EOL - current cycle (in cycles).
"""

import numpy as np

from src.models import predict

MAX_CYCLES_SEARCHED = 2000  # beyond this we say "not reached"


def threshold_ah(kind, value, c0):
    """Turn an EOL definition into a capacity in Ah.

    kind = "absolute": value is already in Ah (e.g. 1.4).
    kind = "relative": value is a fraction of the initial capacity c0.
    """
    if kind == "absolute":
        return float(value)
    if kind == "relative":
        return float(value) * float(c0)
    raise ValueError(f"Unknown threshold kind: {kind}")


def observed_eol(cycles, capacity, threshold):
    """First cycle with capacity < threshold, or None if never (censored)."""
    cycles = np.asarray(cycles)
    below = np.asarray(capacity) < threshold
    if not below.any():
        return None
    return int(cycles[np.argmax(below)])


def predicted_eol(model_name, params, c0, first_cycle, threshold,
                  max_x=MAX_CYCLES_SEARCHED):
    """First cycle where the model capacity drops below threshold, or None."""
    x = np.arange(0, max_x + 1)
    capacity = c0 * predict(model_name, params, x)
    below = capacity < threshold
    if not below.any():
        return None
    return int(first_cycle + x[np.argmax(below)])
