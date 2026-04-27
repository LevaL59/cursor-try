from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, pi, sin

from surface import Periodicity, Point3D, Surface, SurfaceEvaluation
from vector_utils import Vector3, Vector3D


@dataclass(frozen=True)
class Ellipsoid(Surface):
    """
    Ellipsoid parameterization:
        P(u, v) = center
                  + rx*cos(v)*cos(u)*x_dir
                  + ry*cos(v)*sin(u)*y_dir
                  + rz*sin(v)*z_dir

    Expected basis:
      - x_dir, y_dir span equatorial plane
      - z_dir is computed as normalize(cross(x_dir, y_dir))
    """

    center: Point3D
    radius_x: float
    radius_y: float
    radius_z: float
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
                Vector3.scale(self.x_dir, self.radius_x * cv * cu),
                Vector3.scale(self.y_dir, self.radius_y * cv * su),
            ),
            Vector3.scale(self.z_dir, self.radius_z * sv),
        )
        point = Vector3.add(self.center, point_offset)

        if include_derivatives:
            du = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius_x * cv * su),
                Vector3.scale(self.y_dir, self.radius_y * cv * cu),
            )
            dv = Vector3.add(
                Vector3.add(
                    Vector3.scale(self.x_dir, -self.radius_x * sv * cu),
                    Vector3.scale(self.y_dir, -self.radius_y * sv * su),
                ),
                Vector3.scale(self.z_dir, self.radius_z * cv),
            )
        else:
            du = None
            dv = None

        if include_second_derivatives:
            duu = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius_x * cv * cu),
                Vector3.scale(self.y_dir, -self.radius_y * cv * su),
            )
            duv = Vector3.add(
                Vector3.scale(self.x_dir, self.radius_x * sv * su),
                Vector3.scale(self.y_dir, -self.radius_y * sv * cu),
            )
            dvv = Vector3.add(
                Vector3.add(
                    Vector3.scale(self.x_dir, -self.radius_x * cv * cu),
                    Vector3.scale(self.y_dir, -self.radius_y * cv * su),
                ),
                Vector3.scale(self.z_dir, -self.radius_z * sv),
            )
        else:
            duu = None
            duv = None
            dvv = None

        if include_normal:
            du_for_normal = Vector3.add(
                Vector3.scale(self.x_dir, -self.radius_x * cv * su),
                Vector3.scale(self.y_dir, self.radius_y * cv * cu),
            )
            dv_for_normal = Vector3.add(
                Vector3.add(
                    Vector3.scale(self.x_dir, -self.radius_x * sv * cu),
                    Vector3.scale(self.y_dir, -self.radius_y * sv * su),
                ),
                Vector3.scale(self.z_dir, self.radius_z * cv),
            )
            normal = Vector3.normalize(Vector3.cross(dv_for_normal, du_for_normal))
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
        return (2.0 * pi, 2.0 * pi)
