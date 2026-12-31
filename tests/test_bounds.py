import math

import jax
import jax.numpy as jnp
import numpy as np

from src import interval as iv
from src.interval import Interval


def test_derivative_intervals():
    x = jnp.array([[0., math.pi / 4, -0.3]])
    t, u = jnp.tan(x), jnp.tanh(x)
    for bound, expected in (
        (iv.iv_tan_fpp, 2*t*(1+t**2)),
        (iv.iv_tan_fppp, 2 + 8*t**2 + 6*t**4),
        (iv.iv_tanh_fpp, -2*u*(1-u**2)),
        (iv.iv_tanh_fppp, -2 + 8*u**2 - 6*u**4),
    ):
        point = bound(Interval(x, x))
        np.testing.assert_allclose([point.lo, point.hi], [expected, expected], atol=2e-6)

    positive = Interval(jnp.array([[1.]]), jnp.array([[4.]]))
    for bound, lo, hi in (
        (iv.iv_sqrt_fpp, -1/4, -1/32),
        (iv.iv_sqrt_fppp, 3/256, 3/8),
        (iv.iv_log_fpp, -1, -1/16),
        (iv.iv_log_fppp, 1/32, 2),
    ):
        result = bound(positive)
        np.testing.assert_allclose([result.lo.item(), result.hi.item()], [lo, hi])


def test_jit_domains():
    @jax.jit
    def bounds(x):
        return (x.recip(), Interval.zeros_like(x.lo).div(x), iv.iv_log(x),
                iv.iv_sqrt(x), iv.iv_pow_scalar(x, -0.5), iv.iv_log_fppp(x),
                iv.iv_tan(x), iv.iv_tan_fpp(x), iv.iv_tan_fppp(x))

    x = Interval(jnp.array([[-2., -1., 0., 0.25, 1.5]]),
                 jnp.array([[-1.8, 0.1, 1., 1., 1.6]]))
    for result, invalid in zip(bounds(x), [[1, 2]]*2 + [[0, 1, 2], [0, 1], [0, 1, 2], [0, 1, 2]] + [[4]]*3):
        mask = np.isin(np.arange(5), invalid)[None, :]
        np.testing.assert_array_equal(jnp.isneginf(result.lo), mask)
        np.testing.assert_array_equal(jnp.isposinf(result.hi), mask)
        assert jnp.all(result.lo <= result.hi)
