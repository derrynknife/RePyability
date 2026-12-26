"""A part replaced over opportunities, worked out plainly: a sweep backward
over a fine grid, for the tests to hold the calendar policies to."""

import math

import numpy as np


def swept(sf, prices, step, failure, rate=0.0, limits=None, oldest=None):
    """The cost of a new part, and of those after it, from each step of
    ``prices`` on, nothing counted past the last. ``prices`` is what a
    planned replacement costs at each step (``inf``: none is made), and a
    part is replaced where that is the cheaper, or once at least the
    ``limits`` old. A failure falls in the middle of its step, where the
    part after it is as good as put in half at each of its ends; ``rate``
    discounts continuously."""
    ages = np.arange(int(math.ceil(oldest / step)) + 1) * step
    held = sf(ages)
    kept = sf(ages + step) / held
    fails = 1.0 - kept
    whole, half = math.exp(-rate * step), math.exp(-0.5 * rate * step)
    values = np.zeros(ages.size)
    new = np.empty(prices.size + 1)
    new[-1] = 0.0
    for n in range(prices.size - 1, -1, -1):
        later = np.append(values[1:], values[-1])
        # A new part's own failure in this step puts one in at its start.
        found = kept[0] * whole * later[0]
        found += fails[0] * half * (failure + 0.5 * half * values[0])
        start = found / (1.0 - 0.5 * fails[0])
        after = half * failure + 0.5 * (start + whole * values[0])
        values = whole * kept * later + fails * after
        values[0] = start
        if prices[n] < math.inf:
            if limits is None:
                values = np.minimum(values, prices[n] + start)
            else:
                old = ages >= limits[n] - 1e-9 * step
                values[old] = prices[n] + start
        new[n] = start
    return new
