from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, pi, sin

from surface import Periodicity, Point3D, Surface, SurfaceEvaluation
from vector_utils import Vector3, Vector3D


@dataclass(frozen=True)
class Cylinder(Surface):
    """
    Cylinder parameterization:
        P(u, v) = origin + r*cos(u)*x_dir + r*sin(u)*y_dir + v*axis_dir

    Expected basis:
      - x_dir, y_dir span the radial plane
      - axis_dir is computed as normalize(cross(x_dir, y_dir))
    """

    origin: Point3D
    radius: float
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

        radial = Vector3.add(Vector3.scale(self.x_dir, cu), Vector3.scale(self.y_dir, su))
        point = Vector3.add(
            Vector3.add(self.origin, Vector3.scale(radial, self.radius)),
            Vector3.scale(self.axis_dir, v),
        )

        if include_derivatives:
            du = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius * su),
                Vector3.scale(self.y_dir, self.radius * cu),
            )
            dv = self.axis_dir
        else:
            du = None
            dv = None

        if include_second_derivatives:
            duu = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius * cu),
                Vector3.scale(self.y_dir, -self.radius * su),
            )
            duv = Vector3.zero()
            dvv = Vector3.zero()
        else:
            duu = None
            duv = None
            dvv = None

        normal = Vector3.normalize(radial) if include_normal else None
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
