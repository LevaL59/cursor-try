from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, pi, sin, tan

from surface import Periodicity, Point3D, Surface, SurfaceEvaluation
from vector_utils import Vector3, Vector3D


@dataclass(frozen=True)
class Cone(Surface):
    """
    Cone parameterization:
        P(u, v) = pole + (v*tan(angle))*cos(u)*x_dir + (v*tan(angle))*sin(u)*y_dir + v*axis_dir

    Expected basis:
      - x_dir, y_dir span the radial plane
      - axis_dir is computed as normalize(cross(x_dir, y_dir))
      - angle is the semi-angle between axis and a cone generatrix
    """

    pole: Point3D
    angle: float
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
        slope = tan(self.angle)
        radius_v = v * slope

        radial_unit = Vector3.add(Vector3.scale(self.x_dir, cu), Vector3.scale(self.y_dir, su))
        radial = Vector3.scale(radial_unit, radius_v)
        point = Vector3.add(self.pole, Vector3.add(radial, Vector3.scale(self.axis_dir, v)))

        if include_derivatives:
            du = Vector3.add(
                Vector3.scale(self.x_dir, -radius_v * su),
                Vector3.scale(self.y_dir, radius_v * cu),
            )
            dv = Vector3.add(Vector3.scale(radial_unit, slope), self.axis_dir)
        else:
            du = None
            dv = None

        if include_second_derivatives:
            duu = Vector3.add(
                Vector3.scale(self.x_dir, -radius_v * cu),
                Vector3.scale(self.y_dir, -radius_v * su),
            )
            duv = Vector3.add(
                Vector3.scale(self.x_dir, -slope * su),
                Vector3.scale(self.y_dir, slope * cu),
            )
            dvv = Vector3.zero()
        else:
            duu = None
            duv = None
            dvv = None

        if include_normal:
            du_for_normal = Vector3.add(
                Vector3.scale(self.x_dir, -radius_v * su),
                Vector3.scale(self.y_dir, radius_v * cu),
            )
            dv_for_normal = Vector3.add(Vector3.scale(radial_unit, slope), self.axis_dir)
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
        return (2.0 * pi, None)
