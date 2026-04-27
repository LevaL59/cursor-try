from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from curve import Curve
from surface import Periodicity, Surface, SurfaceEvaluation
from vector_utils import Vector3, Vector3D


@dataclass(frozen=True)
class RulesSurface(Surface):
    """
    Ruled surface built from one or two base curves.

    Parameterization:
      - u is normalized in [0, 1] and mapped to each base curve range
      - v is blending parameter in [0, 1]

    If curve_b is present:
      S(u, v) = (1 - v) * C1(u) + v * C2(u)

    If curve_b is absent:
      S(u, v) = C1(u) + v * v_vector
    """

    curve_a: Curve
    curve_b: Optional[Curve] = None
    v_vector: Optional[Vector3D] = None

    def _parameter_on_curve(self, curve: Curve, u: float) -> float:
        return curve.start_parameter + u * (curve.end_parameter - curve.start_parameter)

    def evaluate(
        self,
        u: float,
        v: float,
        include_derivatives: bool = True,
        include_second_derivatives: bool = True,
        include_normal: bool = True,
    ) -> SurfaceEvaluation:
        t_a = self._parameter_on_curve(self.curve_a, u)
        eval_a = self.curve_a.evaluate(
            t_a,
            include_derivative=(include_derivatives or include_normal),
            include_tangent=False,
        )
        p_a = eval_a.point

        dt_du_a = self.curve_a.end_parameter - self.curve_a.start_parameter
        d_a_dt = eval_a.derivative or Vector3.zero()
        d_a_du = Vector3.scale(d_a_dt, dt_du_a)

        if self.curve_b is not None:
            t_b = self._parameter_on_curve(self.curve_b, u)
            eval_b = self.curve_b.evaluate(
                t_b,
                include_derivative=(include_derivatives or include_normal),
                include_tangent=False,
            )
            p_b = eval_b.point
            dt_du_b = self.curve_b.end_parameter - self.curve_b.start_parameter
            d_b_dt = eval_b.derivative or Vector3.zero()
            d_b_du = Vector3.scale(d_b_dt, dt_du_b)

            p = Vector3.add(Vector3.scale(p_a, 1.0 - v), Vector3.scale(p_b, v))
            dv_vec = Vector3.add(p_b, Vector3.scale(p_a, -1.0))
            du_vec = Vector3.add(Vector3.scale(d_a_du, 1.0 - v), Vector3.scale(d_b_du, v))
            duv_vec = Vector3.add(d_b_du, Vector3.scale(d_a_du, -1.0))
        else:
            base_v = self.v_vector if self.v_vector is not None else Vector3.zero()
            p = Vector3.add(p_a, Vector3.scale(base_v, v))
            dv_vec = base_v
            du_vec = d_a_du
            duv_vec = Vector3.zero()

        if include_derivatives:
            du = du_vec
            dv = dv_vec
        else:
            du = None
            dv = None

        if include_second_derivatives:
            # Only mixed term is available from first-derivative data.
            duu = None
            duv = duv_vec
            dvv = Vector3.zero()
        else:
            duu = None
            duv = None
            dvv = None

        if include_normal:
            normal = self.oriented_normal(Vector3.normalize(Vector3.cross(du_vec, dv_vec)))
        else:
            normal = None

        return SurfaceEvaluation(
            point=p,
            du=du,
            dv=dv,
            duu=duu,
            duv=duv,
            dvv=dvv,
            normal=normal,
        )

    def is_periodic(self) -> Periodicity:
        # v is a bounded blend factor, so it is non-periodic.
        # u periodicity is inherited from base curve periodicity in normalized space.
        interval_a = self.curve_a.end_parameter - self.curve_a.start_parameter
        if abs(interval_a) <= Vector3.EPS:
            return (None, None)

        period_a = self.curve_a.is_periodic()
        if period_a is None:
            return (None, None)

        u_period_a = abs(period_a / interval_a)

        if self.curve_b is None:
            # Includes v_vector mode: periodicity comes from curve_a.
            return (u_period_a, None)

        interval_b = self.curve_b.end_parameter - self.curve_b.start_parameter
        if abs(interval_b) <= Vector3.EPS:
            return (None, None)

        period_b = self.curve_b.is_periodic()
        if period_b is None:
            return (None, None)

        u_period_b = abs(period_b / interval_b)
        if abs(u_period_a - u_period_b) > Vector3.EPS:
            return (None, None)

        return (u_period_a, None)


