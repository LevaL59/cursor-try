from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import cos, pi, sin
from typing import Optional

from cone import Cone
from cylinder import Cylinder
from surface import Point3D
from vector_utils import Vector3, Vector3D


CurvePeriodicity = Optional[float]


@dataclass(frozen=True)
class CurveEvaluation:
    point: Point3D
    derivative: Optional[Vector3D] = None
    tangent: Optional[Vector3D] = None


@dataclass(frozen=True)
class Curve(ABC):
    """Abstract parametric 3D curve."""

    start_parameter: float
    end_parameter: float

    @abstractmethod
    def evaluate(
        self,
        t: float,
        include_derivative: bool = True,
        include_tangent: bool = True,
    ) -> CurveEvaluation:
        """Evaluate point and optional differential data at parameter t."""
        raise NotImplementedError

    @abstractmethod
    def is_periodic(self) -> CurvePeriodicity:
        """Return parameter period if periodic, otherwise None."""
        raise NotImplementedError

    def _check_periodicity(
        self, candidate_period: CurvePeriodicity, tolerance: float = Vector3.EPS
    ) -> CurvePeriodicity:
        """
        Validate periodicity against the configured parameter interval.
        """
        if candidate_period is None:
            return None

        interval = self.end_parameter - self.start_parameter
        if abs(interval) < tolerance:
            return None

        turns = interval / candidate_period
        nearest_turns = round(turns)
        if abs(turns - nearest_turns) > Vector3.EPS:
            return None

        start_eval = self.evaluate(self.start_parameter, include_derivative=True, include_tangent=False)
        end_eval = self.evaluate(self.end_parameter, include_derivative=True, include_tangent=False)

        if _distance(start_eval.point, end_eval.point) > tolerance:
            return None

        if start_eval.derivative is not None and end_eval.derivative is not None:
            if _distance(start_eval.derivative, end_eval.derivative) > tolerance:
                return None

        return candidate_period


@dataclass(frozen=True)
class Line(Curve):
    origin: Point3D
    direction: Vector3D
    start_parameter: float = 0.0
    end_parameter: float = 1.0

    def evaluate(
        self,
        t: float,
        include_derivative: bool = True,
        include_tangent: bool = True,
    ) -> CurveEvaluation:
        point = Vector3.add(self.origin, Vector3.scale(self.direction, t))
        derivative = self.direction if include_derivative else None
        tangent = Vector3.normalize(self.direction) if include_tangent else None
        return CurveEvaluation(point=point, derivative=derivative, tangent=tangent)

    def is_periodic(self) -> CurvePeriodicity:
        return None


@dataclass(frozen=True)
class Arc(Curve):
    """
    Circular arc parameterized by angle t:
        P(t) = center + r*cos(t)*x_dir + r*sin(t)*y_dir
    """

    center: Point3D
    radius: float
    x_dir: Vector3D
    y_dir: Vector3D
    start_parameter: float = 0.0
    end_parameter: float = 2.0 * pi

    def evaluate(
        self,
        t: float,
        include_derivative: bool = True,
        include_tangent: bool = True,
    ) -> CurveEvaluation:
        ct = cos(t)
        st = sin(t)
        point = Vector3.add(
            self.center,
            Vector3.add(
                Vector3.scale(self.x_dir, self.radius * ct),
                Vector3.scale(self.y_dir, self.radius * st),
            ),
        )
        if include_derivative or include_tangent:
            deriv = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius * st),
                Vector3.scale(self.y_dir, self.radius * ct),
            )
        else:
            deriv = None
        derivative = deriv if include_derivative else None
        tangent = Vector3.normalize(deriv) if include_tangent and deriv is not None else None
        return CurveEvaluation(point=point, derivative=derivative, tangent=tangent)

    def is_periodic(self) -> CurvePeriodicity:
        return self._check_periodicity(2.0 * pi)


@dataclass(frozen=True)
class Ellipse(Curve):
    """
    Ellipse parameterized by angle t:
        P(t) = center + rx*cos(t)*x_dir + ry*sin(t)*y_dir
    """

    center: Point3D
    radius_x: float
    radius_y: float
    x_dir: Vector3D
    y_dir: Vector3D
    start_parameter: float = 0.0
    end_parameter: float = 2.0 * pi

    def evaluate(
        self,
        t: float,
        include_derivative: bool = True,
        include_tangent: bool = True,
    ) -> CurveEvaluation:
        ct = cos(t)
        st = sin(t)
        point = Vector3.add(
            self.center,
            Vector3.add(
                Vector3.scale(self.x_dir, self.radius_x * ct),
                Vector3.scale(self.y_dir, self.radius_y * st),
            ),
        )
        if include_derivative or include_tangent:
            deriv = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius_x * st),
                Vector3.scale(self.y_dir, self.radius_y * ct),
            )
        else:
            deriv = None
        derivative = deriv if include_derivative else None
        tangent = Vector3.normalize(deriv) if include_tangent and deriv is not None else None
        return CurveEvaluation(point=point, derivative=derivative, tangent=tangent)

    def is_periodic(self) -> CurvePeriodicity:
        return self._check_periodicity(2.0 * pi)


@dataclass(frozen=True)
class CylinderSpiral(Curve):
    """
    Spiral on a cylinder using:
      - u(t) = t
      - v(t) = v0 + pitch_per_turn * t / (2*pi)
    """

    cylinder: Cylinder
    v0: float = 0.0
    pitch_per_turn: float = 1.0
    start_parameter: float = 0.0
    end_parameter: float = 2.0 * pi

    def evaluate(
        self,
        t: float,
        include_derivative: bool = True,
        include_tangent: bool = True,
    ) -> CurveEvaluation:
        dv_dt = self.pitch_per_turn / (2.0 * pi)
        u = t
        v = self.v0 + dv_dt * t

        surface_eval = self.cylinder.evaluate(
            u=u,
            v=v,
            include_derivatives=(include_derivative or include_tangent),
            include_second_derivatives=False,
            include_normal=False,
        )
        point = surface_eval.point

        if include_derivative or include_tangent:
            du = surface_eval.du or Vector3.zero()
            dv = surface_eval.dv or Vector3.zero()
            derivative = Vector3.add(du, Vector3.scale(dv, dv_dt))
        else:
            derivative = None

        out_derivative = derivative if include_derivative else None
        tangent = Vector3.normalize(derivative) if include_tangent and derivative is not None else None
        return CurveEvaluation(point=point, derivative=out_derivative, tangent=tangent)

    def is_periodic(self) -> CurvePeriodicity:
        return None


@dataclass(frozen=True)
class ConeSpiral(Curve):
    """
    Spiral on a cone using:
      - u(t) = t
      - v(t) = v0 + slope_per_turn * t / (2*pi)
    """

    cone: Cone
    v0: float = 0.0
    slope_per_turn: float = 1.0
    start_parameter: float = 0.0
    end_parameter: float = 2.0 * pi

    def evaluate(
        self,
        t: float,
        include_derivative: bool = True,
        include_tangent: bool = True,
    ) -> CurveEvaluation:
        dv_dt = self.slope_per_turn / (2.0 * pi)
        u = t
        v = self.v0 + dv_dt * t

        surface_eval = self.cone.evaluate(
            u=u,
            v=v,
            include_derivatives=(include_derivative or include_tangent),
            include_second_derivatives=False,
            include_normal=False,
        )
        point = surface_eval.point

        if include_derivative or include_tangent:
            du = surface_eval.du or Vector3.zero()
            dv = surface_eval.dv or Vector3.zero()
            derivative = Vector3.add(du, Vector3.scale(dv, dv_dt))
        else:
            derivative = None

        out_derivative = derivative if include_derivative else None
        tangent = Vector3.normalize(derivative) if include_tangent and derivative is not None else None
        return CurveEvaluation(point=point, derivative=out_derivative, tangent=tangent)

    def is_periodic(self) -> CurvePeriodicity:
        return None


def _distance(a: Vector3D, b: Vector3D) -> float:
    d0 = a[0] - b[0]
    d1 = a[1] - b[1]
    d2 = a[2] - b[2]
    return (d0 * d0 + d1 * d1 + d2 * d2) ** 0.5
