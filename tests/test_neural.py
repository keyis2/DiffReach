import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.crown_wrapper import crown
from src.reachability import build_linear_tm, impose_control_w_crown
from src.taylor_model import Interval


@pytest.mark.parametrize("with_reference", [True, False])
@jax.enable_x64(True)
def test_controller_state_remainder(with_reference):
    tm = build_linear_tm(jnp.array([[1., 2., 99.]]), jnp.ones((1, 3)))
    tm.R = Interval(jnp.array([[-1., -.25, 0.]], dtype=jnp.float32),
                    jnp.array([[2., .5, 0.]], dtype=jnp.float32))
    hi = jnp.array([[0., 1., 1., 1.]], dtype=jnp.float32)
    ref = jnp.array([[3.]], dtype=hi.dtype) if with_reference else None
    weights = jnp.array([[8., -2., 1.]]) if with_reference else jnp.array([[8., -2.]])
    bound = crown(lambda x: weights @ x, 4, 1, enable_r=True)

    def apply(seed, reference):
        return impose_control_w_crown(seed, bound, -hi, hi, 2, 1, reference)

    for run in (apply, jax.jit(apply)):
        out = run(tm, ref)
        # At z=0, 8*R0 - 2*R1 ranges from -9 to 16.5.
        offset = 7. if with_reference else 4.
        np.testing.assert_allclose(out.P.c[0, 2] + out.R.lo[0, 2], offset - 9.)
        np.testing.assert_allclose(out.P.c[0, 2] + out.R.hi[0, 2], offset + 16.5)
        np.testing.assert_allclose(out.P.L[0, 2], [0., 8., -2., 0.])
        assert out.P.c.dtype == hi.dtype
        assert tm.P.c[0, 2] == 99. and tm.R.hi[0, 2] == 0.
