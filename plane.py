from __future__ import annotations

from dataclasses import dataclass

from surface import Periodicity, Point3D, Surface, SurfaceEvaluation
from vector_utils import Vector3, Vector3D


@dataclass(frozen=True)
class Plane(Surface):
    """
    Plane parameterization:
        P(u, v) = origin + u * u_dir + v * v_dir
    """

    origin: Point3D
    u_dir: Vector3D
    v_dir: Vector3D

    def evaluate(
        self,
        u: float,
        v: float,
        include_derivatives: bool = True,
        include_second_derivatives: bool = True,
        include_normal: bool = True,
    ) -> SurfaceEvaluation:
        point = Vector3.add(
            Vector3.add(self.origin, Vector3.scale(self.u_dir, u)),
            Vector3.scale(self.v_dir, v),
        )
        du = self.u_dir if include_derivatives else None
        dv = self.v_dir if include_derivatives else None
        zero = Vector3.zero()
        duu = zero if include_second_derivatives else None
        duv = zero if include_second_derivatives else None
        dvv = zero if include_second_derivatives else None
        normal = (
            Vector3.normalize(Vector3.cross(self.u_dir, self.v_dir))
            if include_normal
            else None
        )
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
        return (None, None)
