from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Hashable, Iterable, Iterator

import networkx as nx


@dataclass(slots=True)
class Node:
    id: Hashable
    label: Any
    attrs: dict = field(default_factory=dict)


@dataclass(slots=True)
class Edge:
    source: Hashable
    target: Hashable
    label_a: Any
    label_b: Any
    attrs: dict = field(default_factory=dict)


class Graph:
    def __init__(self) -> None:
        self._g = nx.Graph()

    #Nodes

    #Create a new labeled node, raising if the id is already in use.
    def add_node(self, node_id: Hashable, label: Any, **attrs) -> Node:
        if self._g.has_node(node_id):
            raise ValueError(f"node {node_id!r} already exists")
        self._g.add_node(node_id, label=label, attrs=attrs)
        return Node(id=node_id, label=label, attrs=attrs)

    #Delete a node and every edge incident to it.
    def remove_node(self, node_id: Hashable) -> None:
        if not self._g.has_node(node_id):
            raise KeyError(f"node {node_id!r} does not exist")
        self._g.remove_node(node_id)

    #Check whether a node with this id exists.
    def has_node(self, node_id: Hashable) -> bool:
        return self._g.has_node(node_id)

    #Fetch a node by id, raising KeyError if it doesn't exist.
    def get_node(self, node_id: Hashable) -> Node:
        data = self._g.nodes[node_id]
        return Node(id=node_id, label=data["label"], attrs=data["attrs"])

    #Iterate over all nodes in the graph.
    def nodes(self) -> Iterator[Node]:
        return (Node(id=n, label=d["label"], attrs=d["attrs"]) for n, d in self._g.nodes(data=True))

    #Return the total number of nodes.
    def node_count(self) -> int:
        return self._g.number_of_nodes()

    #Edges

    #Create an undirected edge between two existing nodes, raising if one already exists.
    def add_edge(
        self,
        source: Hashable,
        target: Hashable,
        label_a: Any,
        label_b: Any,
        **attrs,
    ) -> Edge:
        if not self._g.has_node(source):
            raise KeyError(f"node {source!r} does not exist")
        if not self._g.has_node(target):
            raise KeyError(f"node {target!r} does not exist")
        if self._g.has_edge(source, target):
            raise ValueError(f"edge {source!r} -- {target!r} already exists")
        self._g.add_edge(source, target, source=source, target=target, label_a=label_a, label_b=label_b, attrs=attrs)
        return Edge(source=source, target=target, label_a=label_a, label_b=label_b, attrs=attrs)

    #Delete the edge between two nodes, raising KeyError if it doesn't exist.
    def remove_edge(self, source: Hashable, target: Hashable) -> None:
        if not self._g.has_edge(source, target):
            raise KeyError(f"edge {source!r} -- {target!r} does not exist")
        self._g.remove_edge(source, target)

    #Check whether an edge exists between two nodes.
    def has_edge(self, source: Hashable, target: Hashable) -> bool:
        return self._g.has_edge(source, target)

    #Fetch the edge between two nodes, raising KeyError if it doesn't exist.
    def get_edge(self, source: Hashable, target: Hashable) -> Edge:
        data = self._g.edges[source, target]
        return Edge(
            source=data["source"],
            target=data["target"],
            label_a=data["label_a"],
            label_b=data["label_b"],
            attrs=data["attrs"],
        )

    #Iterate over all edges in the graph.
    def edges(self) -> Iterator[Edge]:
        return (
            Edge(source=d["source"], target=d["target"], label_a=d["label_a"], label_b=d["label_b"], attrs=d["attrs"])
            for _, _, d in self._g.edges(data=True)
        )

    #Return the total number of edges.
    def edge_count(self) -> int:
        return self._g.number_of_edges()

    #Iterate over edges incident to this node.
    def incident_edges(self, node_id: Hashable) -> Iterator[Edge]:
        return (
            Edge(source=d["source"], target=d["target"], label_a=d["label_a"], label_b=d["label_b"], attrs=d["attrs"])
            for _, _, d in self._g.edges(node_id, data=True)
        )

    #Iterate over the ids of nodes adjacent to this node.
    def neighbors(self, node_id: Hashable) -> Iterator[Hashable]:
        return self._g.neighbors(node_id)

    #Return a copy of the underlying networkx graph, for interop with networkx algorithms.
    def to_networkx(self) -> nx.Graph:
        return self._g.copy()

    #Algorithms

    #Test planarity, returning a PlanarEmbedding if planar, False otherwise. If positions
    #are given, the embedding's rotation system is derived from them (each node's
    #neighbors ordered by angle) instead of from an arbitrary embedding chosen by
    #nx.check_planarity, which matters for graphs that aren't 3-connected: those admit
    #several combinatorially different embeddings, and an arbitrary one can merge faces
    #in a way that doesn't match the layout the positions actually describe.
    def planar_embedding(
        self, positions: dict[Hashable, tuple[float, float]] | None = None
    ) -> nx.PlanarEmbedding | bool:
        if positions is None:
            is_planar, embedding = nx.check_planarity(self._g)
            return embedding if is_planar else False

        rotation = {}
        for node in self._g.nodes():
            x0, y0 = positions[node]
            neighbors = list(self._g.neighbors(node))
            neighbors.sort(key=lambda m: -math.atan2(positions[m][1] - y0, positions[m][0] - x0))
            rotation[node] = neighbors

        embedding = nx.PlanarEmbedding()
        embedding.set_data(rotation)
        try:
            embedding.check_structure()
        except nx.NetworkXException:
            return False
        return embedding

    #Default directory dual graphs are saved to.
    DUALS_DIR = Path(__file__).parent / "Duals"

    #Compute the dual graph from a planar embedding (one dual node per face, one dual
    #edge crossing each original edge) and write it to a JSON file. Raises ValueError
    #if the graph isn't planar. The outermost face is split into one node per edge
    #it borders (instead of a single shared node) so that no two faces end up
    #connected by more than one dual edge; inner faces still share a single node.
    def compute_dual(
        self,
        filename: str | None = None,
        directory: str | Path = DUALS_DIR,
        positions: dict[Hashable, tuple[float, float]] | None = None,
    ) -> Path:
        embedding = self.planar_embedding(positions)
        if embedding is False:
            raise ValueError("graph is not planar; cannot compute a dual graph")

        visited: set[tuple[Hashable, Hashable]] = set()
        faces: list[list[Hashable]] = []
        half_edge_to_face: dict[tuple[Hashable, Hashable], int] = {}
        for v, w in embedding.edges():
            if (v, w) in visited:
                continue
            face_half_edges: set[tuple[Hashable, Hashable]] = set()
            face_nodes = embedding.traverse_face(v, w, face_half_edges)
            face_index = len(faces)
            faces.append(face_nodes)
            for half_edge in face_half_edges:
                half_edge_to_face[half_edge] = face_index
            visited |= face_half_edges

        #By convention, the outer (unbounded) face is the one enclosing the largest
        #area, measured from the actual positions when given — not just counting
        #boundary vertices, since a face with many vertices packed into a small
        #region could otherwise outrank the true, larger outer face. (Tried using the
        #signed area to pick the face whose winding is the odd one out, which is the
        #more principled version of this — but empirically the sign of the outer
        #face's own winding isn't fixed relative to the inner faces': it came out
        #negative for a plain 4-cycle and positive for a triangulated mesh with the
        #same code, so whatever convention traverse_face is following isn't the simple
        #"interior always on one side" rule this assumed. Absolute area sidesteps that
        #ambiguity entirely and was verified to agree with the vertex-count heuristic
        #on both cases.) Without positions there's no geometry to measure, so fall
        #back to the vertex-count heuristic.
        if positions is not None:
            def _face_area(face: list[Hashable]) -> float:
                area = 0.0
                n = len(face)
                for i in range(n):
                    x1, y1 = positions[face[i]]
                    x2, y2 = positions[face[(i + 1) % n]]
                    area += x1 * y2 - x2 * y1
                return abs(area)
            outer_face_index = max(range(len(faces)), key=lambda i: _face_area(faces[i]))
        else:
            outer_face_index = max(range(len(faces)), key=lambda i: len(faces[i]))

        def dual_node_id(face_index: int) -> str:
            return f"face{face_index}"

        nodes = [
            {"id": dual_node_id(i), "label": "", "attrs": {"boundary": list(face)}}
            for i, face in enumerate(faces)
            if i != outer_face_index
        ]

        outer_node_count = 0

        #Inner faces share one node; the outer face gets a fresh node per crossing.
        def endpoint_for(half_edge: tuple[Hashable, Hashable]) -> str:
            nonlocal outer_node_count
            face_index = half_edge_to_face[half_edge]
            if face_index != outer_face_index:
                return dual_node_id(face_index)
            node_id = f"face{outer_face_index}_{outer_node_count}"
            outer_node_count += 1
            nodes.append({"id": node_id, "label": "", "attrs": {"crossing": list(half_edge)}})
            return node_id

        edges = [
            {
                "source": endpoint_for((edge.source, edge.target)),
                "target": endpoint_for((edge.target, edge.source)),
                "label_a": edge.label_a,
                "label_b": edge.label_b,
                "attrs": {"crosses": [edge.source, edge.target]},
            }
            for edge in self.edges()
        ]

        if filename is None:
            filename = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{filename}.json"
        path.write_text(json.dumps({"nodes": nodes, "edges": edges}, indent=2))
        return path

    #Persistence

    #Default directory graphs are saved to and loaded from.
    GRAPHS_DIR = Path(__file__).parent / "Graphs"

    #Write the graph to a JSON file, defaulting the filename to the current date and time.
    def save(self, filename: str | None = None, directory: str | Path = GRAPHS_DIR) -> Path:
        if filename is None:
            filename = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{filename}.json"
        data = {
            "nodes": [{"id": node.id, "label": node.label, "attrs": node.attrs} for node in self.nodes()],
            "edges": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "label_a": edge.label_a,
                    "label_b": edge.label_b,
                    "attrs": edge.attrs,
                }
                for edge in self.edges()
            ],
        }
        path.write_text(json.dumps(data, indent=2))
        return path

    #Build a graph from a JSON file previously written by save().
    @classmethod
    def load(cls, filename: str | Path, directory: str | Path = GRAPHS_DIR) -> Graph:
        path = Path(directory) / filename
        if path.suffix != ".json":
            path = path.with_suffix(".json")
        data = json.loads(path.read_text())
        graph = cls()
        for node in data["nodes"]:
            graph.add_node(node["id"], node["label"], **node["attrs"])
        for edge in data["edges"]:
            graph.add_edge(
                edge["source"],
                edge["target"],
                edge["label_a"],
                edge["label_b"],
                **edge["attrs"],
            )
        return graph


#Return a maximum-cardinality matching over the given edges (pairs of hashable ids) —
#the same computation the viewer's "Contract" button uses to highlight matched edges
#and report μ (the count of edges in the returned matching).
def max_cardinality_matching(edges: Iterable[tuple[Hashable, Hashable]]) -> set[tuple[Hashable, Hashable]]:
    g = nx.Graph()
    g.add_edges_from(edges)
    return nx.max_weight_matching(g, maxcardinality=True)
