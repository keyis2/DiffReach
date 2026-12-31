from collections import namedtuple
from typing import Callable, Union

import jax
import jax.numpy as jnp
import jax_verify as jv

from src.taylor_model import Interval
import src.settings as settings

dtype = jnp.float32 if not settings.CONFIG["FP64_IN_CROWN"] else jnp.float64

""" 
code adapted from immrax.
"""

bound_propagation = jv.src.bound_propagation
concretization = jv.src.concretization
synthetic_primitives = jv.src.synthetic_primitives
backward_crown = jv.src.linear.backward_crown
linear_relaxations = jv.src.linear.linear_relaxations


class LinFunExtractionConcretizer(concretization.BackwardConcretizer):
    """Linear function extractor.

    Given an objective over an output, extract the corresponding linear
    function over a target node.
    The relation between the output node and the target node are obtained by
    propagating backward the `base_transform`.
    """

    def __init__(self, base_transform, target_index, obj):
        self._base_transform = base_transform
        self._target_index = target_index
        self._obj = obj

    def should_handle_as_subgraph(self, primitive):
        return self._base_transform.should_handle_as_subgraph(primitive)

    def concretize_args(self, primitive):
        return self._base_transform.concretize_args(primitive)

    def concrete_bound(self, graph, inputs, env, node_ref):
        # Let CROWN bound inputs to nonlinearities as usual. For the single
        # vector output, stop before concretization to retain both affine forms.
        # Subgraph outputs can alias the same graph node under different variables.
        if env[node_ref] is not env[graph.outputs[0]]:
            return backward_crown.backward_crown_concretizer.concrete_bound(
                graph, inputs, env, node_ref
            )

        initial_lin_expression = linear_relaxations.LinearExpression(
            self._obj, jnp.zeros(self._obj.shape[:1])
        )
        target_linfun, _ = graph.backward_propagation(
            self._base_transform,
            env,
            {node_ref: initial_lin_expression},
            [self._target_index],
        )
        return target_linfun


class CROWNResult(namedtuple("CROWNResult", ["lC", "uC", "ld", "ud"])):
    def __call__(self, x: Union[jax.Array, Interval]) -> Interval:
        if isinstance(x, Interval):
            lCp = jnp.clip(self.lC, 0, jnp.inf)
            lCn = jnp.clip(self.lC, -jnp.inf, 0)
            uCp = jnp.clip(self.uC, 0, jnp.inf)
            uCn = jnp.clip(self.uC, -jnp.inf, 0)
            lo = x.lo[..., None]
            hi = x.hi[..., None]
            return Interval(
                (lCp @ lo + lCn @ hi).squeeze(-1) + self.ld,
                (uCn @ lo + uCp @ hi).squeeze(-1) + self.ud,
            )
        elif isinstance(x, jax.Array):
            x = x[..., None]
            return Interval((self.lC @ x).squeeze(-1) + self.ld, (self.uC @ x).squeeze(-1) + self.ud)


def affine_crown(crown_nn, box_lo, box_hi, weight, coeff, output_dtype,
                 remainder: Interval | None = None):
    """Return batched slope, center and radius over the retained variables z.

    With disturbances, CROWN sees [z, state remainder, zero reference noise].
    Only the first V columns are retained in the Taylor polynomial.
    """
    V = box_lo.shape[1]
    lo, hi = box_lo, box_hi
    if remainder is not None:
        fixed = weight.shape[1] - remainder.lo.shape[1]
        zeros = jnp.zeros((lo.shape[0], fixed), dtype=lo.dtype)
        lo = jnp.concatenate((lo, remainder.lo, zeros), axis=1)
        hi = jnp.concatenate((hi, remainder.hi, zeros), axis=1)

    if settings.CONFIG["FP64_IN_CROWN"]:
        lo, hi = lo.astype(jnp.float64), hi.astype(jnp.float64)
        weight, coeff = weight.astype(jnp.float64), coeff.astype(jnp.float64)

    def one(l, h, w, c):
        res = crown_nn(Interval(l, h), w, c)
        return res.lC, res.uC, res.ld, res.ud

    lower, upper, bl, bu = jax.vmap(one)(lo, hi, weight, coeff)

    if remainder is not None:
        # Eliminate each disturbance using its own bound's slope.
        state = slice(V, V + remainder.lo.shape[1])
        lR, uR = lower[..., state], upper[..., state]
        rl, rh = remainder.lo[:, None, :], remainder.hi[:, None, :]
        bl = bl + jnp.sum(lR * jnp.where(lR >= 0, rl, rh), axis=-1)
        bu = bu + jnp.sum(uR * jnp.where(uR >= 0, rh, rl), axis=-1)

    # For slopes T-d and T+d, subtract/add max_z d @ z from/to the
    # respective biases. This also works on asymmetric and point boxes.
    lower, upper = lower[..., :V], upper[..., :V]
    slope = (lower + upper) * 0.5
    d = (upper - lower) * 0.5
    slack = jnp.maximum(d * lo[:, None, :V], d * hi[:, None, :V]).sum(axis=-1)
    center = (bl + bu) * 0.5
    radius = (bu - bl) * 0.5 + slack
    return slope.astype(output_dtype), center.astype(output_dtype), radius.astype(output_dtype)


def crown(
    f: Callable[..., jax.Array], in_len:int, out_len: int, enable_r:bool = False
) -> Callable[..., CROWNResult]:

    obj = (jnp.vstack([jnp.eye(out_len, dtype=dtype), -jnp.eye(out_len, dtype=dtype)]))

    def F(init_bound, affine_weight: jax.Array = jnp.eye(in_len, dtype=dtype), affine_coeff: jax.Array = jnp.zeros((in_len,), dtype=dtype) ) -> CROWNResult:
        """Run CROWN but return linfuns rather than concretized IntervalBounds.

        Parameters
        ----------
        bound :
            Bounds on the inputs of the function.

        Returns
        -------


        """

        bound = jv.IntervalBound(init_bound.lo, init_bound.hi)
        def f_wrapped_wo_r(x):
            x = jnp.dot(affine_weight, x) + affine_coeff
            return f(x)

        def f_wrapped_r(x):
            x_ = x[:in_len]
            r = x[in_len:]
            x = jnp.dot(affine_weight, x_) + affine_coeff + r
            return f(x)

        f_wrapped = f_wrapped_r if enable_r else f_wrapped_wo_r

        # As we want to extract some linfuns that are in the middle of two linear
        # layers, we want to avoid the linear operator fusion.
        simplifier_composition = synthetic_primitives.simplifier_composition
        default_simplifier_without_linear = simplifier_composition(
            synthetic_primitives.activation_simplifier,
            synthetic_primitives.hoist_constant_computations,
        )

        extractor = LinFunExtractionConcretizer(
            backward_crown.backward_crown_transform, (0,), obj
        )
        target_linfuns, _ = bound_propagation.bound_propagation(
            concretization.BackwardConcretizingAlgorithm(extractor),
            f_wrapped,
            bound,
            graph_simplifier=default_simplifier_without_linear,
        )

        return CROWNResult(
            lC=target_linfuns[0].lin_coeffs[:out_len, :],
            uC=-target_linfuns[0].lin_coeffs[out_len:, :],
            ld=target_linfuns[0].offset[:out_len],
            ud=-target_linfuns[0].offset[out_len:],
        )

    return F
