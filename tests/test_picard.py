import jax.numpy as jnp

from src.picard import remainder_picard
from src.taylor_model import Interval, QuadTM


def test_zero_raw_remainder_does_not_imply_inclusion():
    # x(0) = 0, x' = 1 gives P_image = t and R_image = [0, 0].
    # Relative to P_seed = 0 the image needs [0, 1], outside [-0.5, 0.5].
    x0 = QuadTM.zeros(1, 1, 2)
    radius = jnp.array([[0.5]])
    seed = QuadTM(x0.P, Interval(-radius, radius))
    _, included = remainder_picard(
        lambda x, lo, hi: QuadTM.const(1, 1, 2, 1.0),
        x0, seed, 1.0, jnp.array([[0., -1.]]), jnp.array([[1., 1.]]),
        rounds=0,
    )
    assert not included.item()
