from __future__ import annotations

from typing import Tuple


Vector3D = Tuple[float, float, float]


class Vector3:
    EPS = 1e-9

    @staticmethod
    def add(a: Vector3D, b: Vector3D) -> Vector3D:
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

    @staticmethod
    def scale(v: Vector3D, s: float) -> Vector3D:
        return (v[0] * s, v[1] * s, v[2] * s)

    @staticmethod
    def cross(a: Vector3D, b: Vector3D) -> Vector3D:
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    @staticmethod
    def norm(v: Vector3D) -> float:
        squared = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
        if squared < 0.0 and abs(squared) <= Vector3.EPS:
            return 0.0
        return squared ** 0.5

    @staticmethod
    def normalize(v: Vector3D) -> Vector3D:
        n = Vector3.norm(v)
        if n <= Vector3.EPS:
            return Vector3.zero()
        return (v[0] / n, v[1] / n, v[2] / n)

    @staticmethod
    def zero() -> Vector3D:
        return (0.0, 0.0, 0.0)

    @staticmethod
    def distance(a: Vector3D, b: Vector3D) -> float:
        return Vector3.norm((a[0] - b[0], a[1] - b[1], a[2] - b[2]))

    @staticmethod
    def are_parallel(a: Vector3D, b: Vector3D) -> bool:
        norm_a = Vector3.norm(a)
        norm_b = Vector3.norm(b)
        if norm_a <= Vector3.EPS or norm_b <= Vector3.EPS:
            return norm_a <= Vector3.EPS and norm_b <= Vector3.EPS

        cross_norm = Vector3.norm(Vector3.cross(a, b))
        threshold = Vector3.EPS * norm_a * norm_b
        delta = cross_norm - threshold
        if delta < 0.0 and abs(delta) <= Vector3.EPS:
            return True
        return delta <= 0.0
