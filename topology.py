from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from surface import Point3D, Surface


UVCoord = Tuple[float, float]
UVEnvelope = Tuple[UVCoord, UVCoord]
Box3D = Tuple[Point3D, Point3D]


@dataclass
class Face:
    surface: Surface
    first_contour: Optional[Contour] = None
    uv_envelope: Optional[UVEnvelope] = None
    box3d: Optional[Box3D] = None


@dataclass
class Edge:
    face_a: Face
    face_b: Optional[Face] = None
    # UV samples per present face: [(face, [(u, v), ...]), ...]
    uv_coordinates_by_face: List[Tuple[Face, List[UVCoord]]] = field(default_factory=list)
    # Per-face contour link to the next edge in traversal order.
    next_edge_by_face: List[Tuple[Face, Edge]] = field(default_factory=list)

    def faces(self) -> Tuple[Face, ...]:
        if self.face_b is None:
            return (self.face_a,)
        return (self.face_a, self.face_b)

    def set_next_edge(self, face: Face, next_edge: Edge) -> None:
        for idx, (stored_face, _) in enumerate(self.next_edge_by_face):
            if stored_face is face:
                self.next_edge_by_face[idx] = (face, next_edge)
                return
        self.next_edge_by_face.append((face, next_edge))

    def next_edge(self, face: Face) -> Optional[Edge]:
        for stored_face, edge in self.next_edge_by_face:
            if stored_face is face:
                return edge
        return None


@dataclass
class EdgeChain:
    edge: Edge
    uv_envelope: Optional[UVEnvelope] = None
    box3d: Optional[Box3D] = None


@dataclass
class Contour:
    edge: Edge
    next_contour: Optional[Contour] = None
    edge_chains: Optional[List[EdgeChain]] = None
    uv_envelope: Optional[UVEnvelope] = None
    box3d: Optional[Box3D] = None
