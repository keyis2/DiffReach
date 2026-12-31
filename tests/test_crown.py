import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from src._crown import CROWNResult, Interval, crown


@pytest.mark.parametrize("remainder", [False, True])
def test_affine_in_original_coordinates(remainder):
    weight = jnp.array([[1., -2.], [3., 0.], [-1., 1.]])
    bias = jnp.array([2., -1., 3.])
    matrix = jnp.array([[1., -2., 3.], [-1., 0., 2.]])
    offset = jnp.array([0.5, -1.])

    # A nested call exposes the output under both inner and outer variables.
    @jax.custom_jvp
    def model(x):
        return matrix @ x + offset

    @model.defjvp
    def model_jvp(primals, tangents):
        return model(*primals), matrix @ tangents[0]

    compute = crown(model, in_len=2, out_len=2, enable_r=remainder)
    ones = jnp.ones(5 if remainder else 2)
    result = jax.jit(compute)(
        init_bound=Interval(-ones, ones), affine_weight=weight, affine_coeff=bias
    )
    expected = matrix @ weight
    if remainder:
        expected = jnp.concatenate((expected, matrix), axis=1)
    assert isinstance(result, CROWNResult)
    for slopes in (result.lC, result.uC):
        assert_allclose(slopes, expected)
    for intercept in (result.ld, result.ud):
        assert_allclose(intercept, model(bias))


def test_nonlinear_point_and_box_enclosure():
    def model(x):
        return jnp.abs(jax.nn.relu(x) - 0.25)

    box = Interval(jnp.array([-1., -2.]), jnp.array([2., 1.]))
    result = crown(model, 2, 2)(box)
    assert not jnp.allclose(result.lC, result.uC)

    grid = jnp.linspace(box.lo, box.hi, 17)
    points = jnp.stack(jnp.meshgrid(*grid.T), axis=-1)
    values = model(points)
    bounds = result(points)
    assert jnp.all(bounds.lo <= values + 1e-6)
    assert jnp.all(bounds.hi >= values - 1e-6)
    enclosure = result(box)
    assert_allclose(enclosure.lo, bounds.lo.min((0, 1)), atol=1e-6)
    assert_allclose(enclosure.hi, bounds.hi.max((0, 1)), atol=1e-6)


def test_batched_forms_and_weight_gradient():
    box = Interval(jnp.array([-1.]), jnp.array([2.]))
    compute = crown(jax.nn.relu, 1, 1)
    weights = jnp.array([[[2.]], [[3.]]])
    forms = jax.jit(jax.vmap(compute, in_axes=(None, 0)))(box, weights)
    assert_allclose(forms(box).hi, [[4.], [6.]], rtol=1e-6)

    def upper(weight):
        return compute(box, weight)(box).hi.sum()

    assert_allclose(jax.jit(jax.grad(upper))(weights[0]), [[2.]], rtol=1e-6)
