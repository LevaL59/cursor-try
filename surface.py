from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


Point3D = Tuple[float, float, float]
Periodicity = Tuple[Optional[float], Optional[float]]


class NormalSide(Enum):
    WITH_DU_DV_CROSS = 1
    OPPOSITE_DU_DV_CROSS = -1


@dataclass(frozen=True)
class SurfaceEvaluation:
    point: Point3D
    du: Optional[Point3D] = None
    dv: Optional[Point3D] = None
    duu: Optional[Point3D] = None
    duv: Optional[Point3D] = None
    dvv: Optional[Point3D] = None
    normal: Optional[Point3D] = None


@dataclass(frozen=True)
class Surface(ABC):
    """Abstract geometric surface parameterized by (u, v)."""
    normal_side: NormalSide = NormalSide.WITH_DU_DV_CROSS

    def point_at(self, u: float, v: float) -> Point3D:
        """Map parameter coordinates (u, v) to a 3D point (x, y, z)."""
        return self.evaluate(u, v).point

    def oriented_normal(self, normal: Optional[Point3D]) -> Optional[Point3D]:
        if normal is None:
            return None
        if self.normal_side == NormalSide.WITH_DU_DV_CROSS:
            return normal
        return (-normal[0], -normal[1], -normal[2])

    @abstractmethod
    def evaluate(
        self,
        u: float,
        v: float,
        include_derivatives: bool = True,
        include_second_derivatives: bool = True,
        include_normal: bool = True,
    ) -> SurfaceEvaluation:
        """
        Return point and optional differential quantities.
        """
        raise NotImplementedError

    @abstractmethod
    def is_periodic(self) -> Periodicity:
        """
        Return periodicity for (u, v) as (u_period, v_period).
        Use None for non-periodic directions.
        """
        raise NotImplementedError
