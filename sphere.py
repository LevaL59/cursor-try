from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, pi, sin

from surface import Periodicity, Point3D, Surface, SurfaceEvaluation
from vector_utils import Vector3, Vector3D


@dataclass(frozen=True)
class Sphere(Surface):
    """
    Sphere parameterization:
        P(u, v) = center
                  + r*cos(v)*cos(u)*x_dir
                  + r*cos(v)*sin(u)*y_dir
                  + r*sin(v)*z_dir

    Expected basis:
      - x_dir, y_dir span equatorial plane
      - z_dir is computed as normalize(cross(x_dir, y_dir))
    """

    center: Point3D
    radius: float
    x_dir: Vector3D
    y_dir: Vector3D
    z_dir: Vector3D = field(init=False)

    def __post_init__(self) -> None:
        z_axis = Vector3.normalize(Vector3.cross(self.x_dir, self.y_dir))
        object.__setattr__(self, "z_dir", z_axis)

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
        cv = cos(v)
        sv = sin(v)

        point_offset = Vector3.add(
            Vector3.add(
                Vector3.scale(self.x_dir, self.radius * cv * cu),
                Vector3.scale(self.y_dir, self.radius * cv * su),
            ),
            Vector3.scale(self.z_dir, self.radius * sv),
        )
        point = Vector3.add(self.center, point_offset)

        if include_derivatives:
            du = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius * cv * su),
                Vector3.scale(self.y_dir, self.radius * cv * cu),
            )
            dv = Vector3.add(
                Vector3.add(
                    Vector3.scale(self.x_dir, -self.radius * sv * cu),
                    Vector3.scale(self.y_dir, -self.radius * sv * su),
                ),
                Vector3.scale(self.z_dir, self.radius * cv),
            )
        else:
            du = None
            dv = None

        if include_second_derivatives:
            duu = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius * cv * cu),
                Vector3.scale(self.y_dir, -self.radius * cv * su),
            )
            duv = Vector3.add(
                Vector3.scale(self.x_dir, self.radius * sv * su),
                Vector3.scale(self.y_dir, -self.radius * sv * cu),
            )
            dvv = Vector3.add(
                Vector3.add(
                    Vector3.scale(self.x_dir, -self.radius * cv * cu),
                    Vector3.scale(self.y_dir, -self.radius * cv * su),
                ),
                Vector3.scale(self.z_dir, -self.radius * sv),
            )
        else:
            duu = None
            duv = None
            dvv = None

        normal = Vector3.normalize(point_offset) if include_normal else None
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
        return (2.0 * pi, 2.0 * pi)
