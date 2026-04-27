from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from curve import Arc, Curve, Line
from cylinder import Cylinder
from plane import Plane
from ruled_surface import RulesSurface
from surface import Point3D, Surface
from topology import Contour, Edge, EdgeChain, Face
from vector_utils import Vector3, Vector3D


@dataclass
class Extrusion:
    curves: List[Curve]
    height: float
    direction: Vector3D

    def build(self) -> List[Face]:
        if not self.curves:
            return []

        direction_unit = Vector3.normalize(self.direction)
        extrusion_vector = Vector3.scale(direction_unit, self.height)

        faces: List[Face] = []
        # Shared side edges by joint point (curve end/start coincidence).
        side_edges: Dict[Tuple[int, int, int], Edge] = {}

        for curve in self.curves:
            surface = self._surface_for_curve(curve, direction_unit, extrusion_vector)
            face = Face(surface=surface)
            faces.append(face)

            start_eval = curve.evaluate(curve.start_parameter, include_derivative=False, include_tangent=False)
            end_eval = curve.evaluate(curve.end_parameter, include_derivative=False, include_tangent=False)
            p_start = start_eval.point
            p_end = end_eval.point
            p_start_top = Vector3.add(p_start, extrusion_vector)
            p_end_top = Vector3.add(p_end, extrusion_vector)

            edge_bottom = Edge(
                face_a=face,
                uv_coordinates_by_face=[(face, [(curve.start_parameter, 0.0), (curve.end_parameter, 0.0)])],
            )
            edge_top = Edge(
                face_a=face,
                uv_coordinates_by_face=[(face, [(curve.start_parameter, 1.0), (curve.end_parameter, 1.0)])],
            )
            edge_left = self._get_or_create_side_edge(side_edges, face, p_start, p_start_top)
            edge_right = self._get_or_create_side_edge(side_edges, face, p_end, p_end_top)

            edge_bottom.set_next_edge(face, edge_right)
            edge_right.set_next_edge(face, edge_top)
            edge_top.set_next_edge(face, edge_left)
            edge_left.set_next_edge(face, edge_bottom)

            contour = Contour(
                edge=edge_bottom,
                edge_chains=[
                    EdgeChain(edge=edge_bottom),
                    EdgeChain(edge=edge_right),
                    EdgeChain(edge=edge_top),
                    EdgeChain(edge=edge_left),
                ],
            )
            face.first_contour = contour

        return faces

    def _surface_for_curve(
        self, curve: Curve, direction_unit: Vector3D, extrusion_vector: Vector3D
    ) -> Surface:
        if isinstance(curve, Line):
            return Plane(origin=curve.origin, u_dir=curve.direction, v_dir=extrusion_vector)

        if isinstance(curve, Arc):
            arc_normal = Vector3.normalize(Vector3.cross(curve.x_dir, curve.y_dir))
            if Vector3.are_parallel(direction_unit, arc_normal):
                return Cylinder(
                    origin=curve.center,
                    radius=curve.radius,
                    x_dir=curve.x_dir,
                    y_dir=curve.y_dir,
                )

        return RulesSurface(curve_a=curve, v_vector=extrusion_vector)

    def _get_or_create_side_edge(
        self,
        side_edges: Dict[Tuple[int, int, int], Edge],
        face: Face,
        p0: Point3D,
        p1: Point3D,
    ) -> Edge:
        key = self._point_key(p0)
        existing = side_edges.get(key)
        if existing is not None:
            if existing.face_b is None and existing.face_a is not face:
                existing.face_b = face
            existing.uv_coordinates_by_face.append((face, [(0.0, 0.0), (0.0, 1.0)]))
            return existing

        edge = Edge(
            face_a=face,
            uv_coordinates_by_face=[(face, [(0.0, 0.0), (0.0, 1.0)])],
        )
        side_edges[key] = edge
        _ = p1  # retained for potential future geometric edge payload
        return edge

    @staticmethod
    def _point_key(p: Point3D) -> Tuple[int, int, int]:
        scale = 1.0 / Vector3.EPS
        return (int(round(p[0] * scale)), int(round(p[1] * scale)), int(round(p[2] * scale)))
