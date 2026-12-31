"""Affine CROWN bounds for a vector function on a single input box."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax_verify.src import bound_propagation, concretization, synthetic_primitives
from jax_verify.src.linear import backward_crown

from .interval import Interval
from .settings import CONFIG


class CROWNResult(NamedTuple):
    """Lower and upper affine forms with trailing (output, input) matrix axes."""

    lC: jax.Array
    uC: jax.Array
    ld: jax.Array
    ud: jax.Array

    def __call__(self, x: jax.Array | Interval) -> Interval:
        if isinstance(x, Interval):
            center, radius = x.midpoint(), x.radius()
            lower = jnp.matvec(self.lC, center) - jnp.matvec(abs(self.lC), radius)
            upper = jnp.matvec(self.uC, center) + jnp.matvec(abs(self.uC), radius)
        else:
            lower, upper = jnp.matvec(self.lC, x), jnp.matvec(self.uC, x)
        return Interval(lower + self.ld, upper + self.ud)


class _CrownTransform(backward_crown.LinearBoundBackwardTransform):
    def primitive_backtransform(self, context, primitive, *args, **params):
        # JAX 0.8.1 adds an accuracy parameter absent from these relaxations.
        if primitive in (jax.lax.exp_p, jax.lax.tanh_p):
            if params.get("accuracy") is None:
                params.pop("accuracy", None)
        return super().primitive_backtransform(context, primitive, *args, **params)


_TRANSFORM = _CrownTransform(
    backward_crown.backward_crown_transform.relaxer,
    (*backward_crown.CONCRETIZE_ARGS_PRIMITIVE, jax.lax.tanh_p),
)


class _AffineOutput(concretization.ChunkedBackwardConcretizer):
    """Keep the final CROWN expressions symbolic in the original input."""

    def concrete_bound(self, graph, inputs, env, node_ref):
        # Nested calls can expose the same node under several JAX variables.
        (output,) = graph.outputs
        if env[node_ref] is not env[output]:
            return super().concrete_bound(graph, inputs, env, node_ref)

        # Lower bounds on -f give upper bounds on f after negation.
        eye = jnp.eye(env[output].shape[0])
        objectives = backward_crown.identity(jnp.concatenate((eye, -eye)))
        (forms,), _ = graph.backward_propagation(
            _TRANSFORM, env, {output: objectives}, [(0,)]
        )
        lower, neg_upper = jnp.split(forms.lin_coeffs, 2)
        bias, neg_bias = jnp.split(forms.offset, 2)
        return CROWNResult(lower, -neg_upper, bias, -neg_bias)


# Linear fusion is incompatible with JAX 0.8.1 in the pinned verifier.
_SIMPLIFY = synthetic_primitives.simplifier_composition(
    synthetic_primitives.activation_simplifier,
    synthetic_primitives.hoist_constant_computations,
)


def crown(f, in_len: int, out_len: int, enable_r: bool = False):
    """Bound f(W @ z + b) or f(W @ z + b + r) in coordinates z or [z, r]."""

    def compute(
        init_bound: Interval, affine_weight=None, affine_coeff=None
    ) -> CROWNResult:
        use_x64 = jax.config.x64_enabled and CONFIG["FP64_IN_CROWN"]
        with jax.enable_x64(use_x64):
            dtype = jnp.float64 if use_x64 else jnp.float32
            if affine_weight is None:
                affine_weight = jnp.eye(in_len)
            weight = jnp.asarray(affine_weight, dtype)
            if affine_coeff is None:
                affine_coeff = jnp.zeros(weight.shape[0])
            bias = jnp.asarray(affine_coeff, dtype)
            size = in_len + (weight.shape[0] if enable_r else 0)
            if init_bound.lo.shape != (size,) or init_bound.hi.shape != (size,):
                raise ValueError(f"Expected input bound vectors of length {size}")
            box = bound_propagation.IntervalBound(
                jnp.asarray(init_bound.lo, dtype), jnp.asarray(init_bound.hi, dtype)
            )

            def model(x):
                y = weight @ x[:in_len] + bias
                if enable_r:
                    y = y + x[in_len:]
                return jnp.reshape(f(y), (out_len,))

            algorithm = concretization.BackwardConcretizingAlgorithm(
                _AffineOutput(_TRANSFORM)
            )
            result, _ = bound_propagation.bound_propagation(
                algorithm, model, box, graph_simplifier=_SIMPLIFY
            )
            return result

    return compute
