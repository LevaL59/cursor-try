from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from curve import Curve, CurveEvaluation, CurvePeriodicity
from surface import Point3D
from vector_utils import Vector3, Vector3D


@dataclass(frozen=True)
class HermiteCurve(Curve):
    """
    Piecewise cubic Hermite spline defined by points and derivatives.

    For N points there are N-1 segments. Parameter t is mapped to segment space
    over [start_parameter, end_parameter], then each segment is evaluated with
    the standard cubic Hermite basis.
    """

    points: Sequence[Point3D]
    derivatives: Sequence[Vector3D]
    start_parameter: float = 0.0
    end_parameter: float = 1.0

    def __post_init__(self) -> None:
        if len(self.points) < 2:
            raise ValueError("HermiteCurve requires at least 2 points.")
        if len(self.points) != len(self.derivatives):
            raise ValueError("points and derivatives must have the same length.")

    def evaluate(
        self,
        t: float,
        include_derivative: bool = True,
        include_tangent: bool = True,
    ) -> CurveEvaluation:
        total_dt = self.end_parameter - self.start_parameter
        if abs(total_dt) <= Vector3.EPS:
            segment_index = 0
            s = 0.0
            ds_dt = 0.0
        else:
            segment_count = len(self.points) - 1
            normalized = (t - self.start_parameter) / total_dt
            segment_pos = normalized * segment_count

            if segment_pos <= 0.0:
                segment_index = 0
                s = 0.0
            elif segment_pos >= segment_count:
                segment_index = segment_count - 1
                s = 1.0
            else:
                segment_index = int(segment_pos)
                s = segment_pos - segment_index

            ds_dt = segment_count / total_dt

        p0 = self.points[segment_index]
        p1 = self.points[segment_index + 1]
        t0 = self.derivatives[segment_index]
        t1 = self.derivatives[segment_index + 1]

        s2 = s * s
        s3 = s2 * s

        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2

        point = Vector3.add(
            Vector3.add(
                Vector3.scale(p0, h00),
                Vector3.scale(t0, h10),
            ),
            Vector3.add(
                Vector3.scale(p1, h01),
                Vector3.scale(t1, h11),
            ),
        )

        if include_derivative or include_tangent:
            dh00 = 6.0 * s2 - 6.0 * s
            dh10 = 3.0 * s2 - 4.0 * s + 1.0
            dh01 = -6.0 * s2 + 6.0 * s
            dh11 = 3.0 * s2 - 2.0 * s

            dp_ds = Vector3.add(
                Vector3.add(
                    Vector3.scale(p0, dh00),
                    Vector3.scale(t0, dh10),
                ),
                Vector3.add(
                    Vector3.scale(p1, dh01),
                    Vector3.scale(t1, dh11),
                ),
            )
            derivative = Vector3.scale(dp_ds, ds_dt)
        else:
            derivative = None

        out_derivative = derivative if include_derivative else None
        tangent = Vector3.normalize(derivative) if include_tangent and derivative is not None else None
        return CurveEvaluation(point=point, derivative=out_derivative, tangent=tangent)

    def is_periodic(self) -> CurvePeriodicity:
        period = self.end_parameter - self.start_parameter
        if abs(period) <= Vector3.EPS:
            return None

        first_point = self.points[0]
        last_point = self.points[-1]
        if Vector3.distance(first_point, last_point) > Vector3.EPS:
            return None

        first_derivative = self.derivatives[0]
        last_derivative = self.derivatives[-1]
        if not Vector3.are_parallel(first_derivative, last_derivative):
            return None

        return abs(period)
