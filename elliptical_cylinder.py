from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, pi, sin

from surface import Periodicity, Point3D, Surface, SurfaceEvaluation
from vector_utils import Vector3, Vector3D


@dataclass(frozen=True)
class EllipticalCylinder(Surface):
    """
    Elliptical cylinder parameterization:
        P(u, v) = origin + rx*cos(u)*x_dir + ry*sin(u)*y_dir + v*axis_dir

    Expected basis:
      - x_dir, y_dir span the ellipse plane
      - axis_dir is computed as normalize(cross(x_dir, y_dir))
    """

    origin: Point3D
    radius_x: float
    radius_y: float
    x_dir: Vector3D
    y_dir: Vector3D
    axis_dir: Vector3D = field(init=False)

    def __post_init__(self) -> None:
        axis = Vector3.normalize(Vector3.cross(self.x_dir, self.y_dir))
        object.__setattr__(self, "axis_dir", axis)

    def evaluate(
        self,
        u: float,
        v: float,
        include_derivatives: bool = True,
        include_second_derivatives: bool = True,
        include_normal: bool = True,
    ) -> SurfaceEvaluation:
        cu = cos(u)
        su = sin(u)

        radial = Vector3.add(
            Vector3.scale(self.x_dir, self.radius_x * cu),
            Vector3.scale(self.y_dir, self.radius_y * su),
        )
        point = Vector3.add(self.origin, Vector3.add(radial, Vector3.scale(self.axis_dir, v)))

        if include_derivatives:
            du = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius_x * su),
                Vector3.scale(self.y_dir, self.radius_y * cu),
            )
            dv = self.axis_dir
        else:
            du = None
            dv = None

        if include_second_derivatives:
            duu = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius_x * cu),
                Vector3.scale(self.y_dir, -self.radius_y * su),
            )
            duv = Vector3.zero()
            dvv = Vector3.zero()
        else:
            duu = None
            duv = None
            dvv = None

        if include_normal:
            # Use geometric normal from tangents for elliptical scaling.
            du_for_normal = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius_x * su),
                Vector3.scale(self.y_dir, self.radius_y * cu),
            )
            normal = Vector3.normalize(Vector3.cross(self.axis_dir, du_for_normal))
        else:
            normal = None
        normal = self.oriented_normal(normal)

        return SurfaceEvaluation(
            point=point,
            du=du,
            dv=dv,
            duu=duu,
            duv=duv,
            dvv=dvv,
            normal=normal,
        )

    def is_periodic(self) -> Periodicity:
        return (2.0 * pi, None)
