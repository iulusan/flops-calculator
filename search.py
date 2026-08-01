from __future__ import annotations

import json
import shutil
import tempfile
from collections import deque
from pathlib import Path
from typing import Callable, Hashable

import networkx as nx

from graph import Graph, max_cardinality_matching

SEARCH_DIR = Path(__file__).parent / "Search"
TREE_DIR = Path(__file__).parent / "Tree"

Positions = dict[Hashable, tuple[float, float]]


#Prefer the embedding described by positions (matching whatever layout the graph was
#viewed at, e.g. in the Toric viewer), falling back to an arbitrary combinatorial
#embedding when the given positions don't happen to embed g (e.g. a flop earlier in
#the search made a face concave under those fixed coordinates). g is assumed planar,
#so the fallback always succeeds.
def _embedding_for(g: Graph, positions: Positions | None) -> nx.PlanarEmbedding:
    if positions is not None:
        emb = g.planar_embedding(positions)
        if emb is not False:
            return emb
    return g.planar_embedding()


#Check whether two planar graphs are isomorphic, raising ValueError if either isn't planar.
#Planar graph isomorphism is solvable in linear time, but networkx has no dedicated
#implementation of that algorithm; VF2++ is its fastest general-purpose isomorphism
#check and runs efficiently on the sparse, bounded-degeneracy graphs planarity implies.
def planar_is_isomorphic(g1: Graph, g2: Graph) -> bool:
    if g1.planar_embedding() is False or g2.planar_embedding() is False:
        raise ValueError("both graphs must be planar to check planar isomorphism")
    return nx.vf2pp_is_isomorphic(g1.to_networkx(), g2.to_networkx())


#Edge label pairs match if (label_a, label_b) agree in either orientation. Shared by
#_labeled_isomorphic (planar_equal) and planar_similar below — nx.Graph is undirected,
#so nx.is_isomorphic hands this each graph's raw stored edge dict with no indication
#of which node the candidate mapping actually sent where. label_a/label_b are tied to
#whichever node happened to be that specific edge's source/target when *that graph*
#created it — an arbitrary fact of each graph's own construction history that has no
#reason to line up between two independently-built graphs. Comparing positionally
#(label_a-to-label_a, label_b-to-label_b) would silently assume it does, and reject
#genuinely-matching graphs whenever the only valid node correspondence requires
#reading an edge's pair the other way around — which, for the dedup loop, would leave
#a duplicate state unrecognized and register it as a spurious new node instead of an
#edge back to the existing one, inflating the search space.
def _edge_labels_match(e1: dict, e2: dict) -> bool:
    return (
        (e1.get("label_a") == e2.get("label_a") and e1.get("label_b") == e2.get("label_b"))
        or (e1.get("label_a") == e2.get("label_b") and e1.get("label_b") == e2.get("label_a"))
    )


#Core check shared by planar_equal and the search-space dedup loop: same structure
#with a bijection that preserves both node labels and edge label pairs (label_a,
#label_b). Does not verify planarity — callers that already know both graphs are
#planar (e.g. anything reachable via flops from a planar graph) can use this directly
#instead of paying to re-verify an invariant that can't fail there.
def _labeled_isomorphic(g1: Graph, g2: Graph) -> bool:
    node_match = lambda n1, n2: n1.get("label") == n2.get("label")
    return nx.is_isomorphic(g1.to_networkx(), g2.to_networkx(),
                            node_match=node_match, edge_match=_edge_labels_match)


#Check whether two planar graphs are equal: same structure with a bijection that preserves
#both node labels and edge label pairs (label_a, label_b). Raises ValueError if either
#graph is not planar.
def planar_equal(g1: Graph, g2: Graph) -> bool:
    if g1.planar_embedding() is False or g2.planar_embedding() is False:
        raise ValueError("both graphs must be planar to check planar equality")
    return _labeled_isomorphic(g1, g2)


#Core check shared by planar_similar and the search-space dedup loop: same structure
#with a bijection that preserves edge label pairs (label_a, label_b) but not
#necessarily node labels. Does not verify planarity — see _labeled_isomorphic for why
#that's safe for callers that already know both graphs are planar (e.g. the
#search-space dedup loop).
def _similar_isomorphic(g1: Graph, g2: Graph) -> bool:
    return nx.is_isomorphic(g1.to_networkx(), g2.to_networkx(), edge_match=_edge_labels_match)


#Check whether two planar graphs are "similar": isomorphic with a bijection that
#preserves edge label pairs (label_a, label_b) but not necessarily node labels — the
#halfway point between planar_is_isomorphic (ignores every label) and planar_equal
#(requires both node and edge labels to match). Nodes/edges are free to be relabeled
#as long as the edge label pairs themselves still line up correctly (in either
#orientation, per _edge_labels_match) under the bijection. Raises ValueError if either
#graph is not planar.
def planar_similar(g1: Graph, g2: Graph) -> bool:
    if g1.planar_embedding() is False or g2.planar_embedding() is False:
        raise ValueError("both graphs must be planar to check planar similarity")
    return _similar_isomorphic(g1, g2)


#Return (source, target) for every floppable edge in g, exactly as stored: label_a
#belongs to the source and label_b to the target, and that pairing is never
#reordered here or anywhere downstream (see _apply_flop).
#An edge is floppable iff: label is (-1,-1), its endpoints share exactly two common
#neighbors, and no edge exists between those two neighbors (only one diagonal present).
def _find_floppable_edges(g: Graph) -> list[tuple[Hashable, Hashable]]:
    result = []
    for edge in g.edges():
        if edge.label_a != -1 or edge.label_b != -1:
            continue
        u, v = edge.source, edge.target
        common = (set(g.neighbors(u)) & set(g.neighbors(v))) - {u, v}
        if len(common) != 2:
            continue
        w1, w2 = tuple(common)
        if g.has_edge(w1, w2):
            continue  # other diagonal already present; not a clean diamond
        result.append((u, v))
    return result


#Apply a flop on the floppable edge source=u, target=v (label (-1,-1)) and return the
#resulting graph.
#
#The planar embedding fixes the diamond around this diagonal:
#  w_top    = third vertex of the face to the LEFT of the half-edge u → v
#  w_bottom = third vertex of the face to the LEFT of the half-edge v → u
#
#Every edge's label_a is tied to its own stored source and label_b to its own stored
#target — that association is fixed at creation and never reinterpreted. The table
#below is therefore keyed by which diamond vertex is the EXPECTED source of a boundary
#edge; when an edge's actual stored source is the other endpoint instead, the two delta
#components are swapped so the update still lands on the label tied to that edge's real
#source/target, not on a recomputed direction.
#
#Label updates alternate sign around the 4-cycle (da applies to the label tied to the
#expected source, db to the expected target):
#  u        → w_top:    da=+1, db=-1
#  w_top    → v:         da=-1, db=+1
#  v        → w_bottom:  da=+1, db=-1
#  w_bottom → u:          da=-1, db=+1
#
#This alternation matters beyond the single flop: flopping back through the *other*
#diagonal of the same 4 vertices (e.g. after a neighboring diamond's flop reintroduces
#it) retraces this same cycle starting one step further around, so each boundary edge
#gets the table entry from the position before it. Only an alternating table cancels
#against itself there; a table where three sides share one sign and one is the odd
#one out (as this used to read) reinforces instead of cancelling on two of the four
#sides, so labels drift by a couple of units every time a diamond flips back through a
#neighbor instead of returning to their prior value — which silently inflates the flop
#search space, since a state that should be recognized as already visited keeps coming
#back out with different labels instead.
#
#The old diagonal (u, v) is removed; the new diagonal (w_top, w_bottom) is added with
#label (-1, -1). Each boundary edge individually conserves label_a + label_b.
#
#positions, when given, pins which of g's (possibly several) combinatorial embeddings
#is used to find w_top/w_bottom, so the diamond identified here matches the one
#actually on screen instead of an arbitrary choice (see _embedding_for).
#
#Raises ValueError if the embedding's face structure doesn't actually describe a
#4-vertex diamond around this edge — a degenerate face with fewer than 3 vertices,
#the same third vertex on both sides, or (checked explicitly below) a face vertex
#that isn't actually adjacent to both u and v in the graph. This last case doesn't
#raise on its own: emb.traverse_face just follows the rotation system and will
#happily return a real, distinct vertex that isn't one of u/v's two common
#neighbors whenever the face to one side of u-v isn't a triangle in the embedding
#being used — _find_floppable_edges's plain-adjacency check has no way to know that
#in advance, since it doesn't consult any embedding. Left unguarded, that mismatch
#would either silently drop the boundary-edge label updates (their frozenset keys
#wouldn't match any real edge) while still adding a spurious diagonal, or crash with
#an unrelated "edge already exists" if that spurious diagonal happens to coincide
#with a real one. Most likely with an arbitrary embedding chosen fresh (no
#positions) for a non-3-connected graph.
def _apply_flop(g: Graph, u: Hashable, v: Hashable, positions: Positions | None = None) -> Graph:
    emb = _embedding_for(g, positions)
    try:
        w_top    = next(n for n in emb.traverse_face(u, v) if n != u and n != v)
        w_bottom = next(n for n in emb.traverse_face(v, u) if n != u and n != v)
    except StopIteration:
        raise ValueError(f"edge {u!r}-{v!r} borders a degenerate face; cannot flop") from None
    if w_top == w_bottom:
        raise ValueError(
            f"edge {u!r}-{v!r} has the same third vertex {w_top!r} on both sides; not a valid diamond"
        )
    for w in (w_top, w_bottom):
        if not (g.has_edge(u, w) and g.has_edge(v, w)):
            raise ValueError(
                f"edge {u!r}-{v!r}: embedding's face vertex {w!r} isn't adjacent to both "
                "endpoints; not a valid diamond"
            )

    diagonal = frozenset([u, v])

    # expected_source[edge_key] = the diamond vertex that must be the edge's stored
    #                             source for delta[edge_key] to apply as-is.
    expected_source: dict[frozenset, Hashable] = {
        frozenset([u,        w_top]):    u,
        frozenset([w_top,    v]):        w_top,
        frozenset([v,        w_bottom]): v,
        frozenset([w_bottom, u]):        w_bottom,
    }
    delta: dict[frozenset, tuple[int, int]] = {
        frozenset([u,        w_top]):    (+1, -1),
        frozenset([w_top,    v]):        (-1, +1),
        frozenset([v,        w_bottom]): (+1, -1),
        frozenset([w_bottom, u]):        (-1, +1),
    }

    new_g = Graph()
    for node in g.nodes():
        new_g.add_node(node.id, node.label, **node.attrs)
    for edge in g.edges():
        key = frozenset([edge.source, edge.target])
        if key == diagonal:
            continue
        if key in expected_source:
            da, db = delta[key]
            # swap delta if this edge's stored source is the other diamond vertex,
            # so da/db still land on the label tied to its actual source/target
            if edge.source != expected_source[key]:
                da, db = db, da
            new_g.add_edge(edge.source, edge.target,
                           edge.label_a + da, edge.label_b + db,
                           **edge.attrs)
        else:
            new_g.add_edge(edge.source, edge.target,
                           edge.label_a, edge.label_b,
                           **edge.attrs)
    new_g.add_edge(w_top, w_bottom, -1, -1)
    return new_g


#Return the size of a maximum matching among the dual's (-1,-1)-labeled edges — the
#same quantity the viewer's "Contract" button reports as μ. Used to label each
#search-space node with the μ of the graph it represents.
def _max_matching_mu(dual_data: dict) -> int:
    edges = [
        (edge["source"], edge["target"])
        for edge in dual_data["edges"]
        if edge["label_a"] == -1 and edge["label_b"] == -1
    ]
    return len(max_cardinality_matching(edges))


#Compute g's dual using positions when they still embed g, falling back to an
#arbitrary embedding otherwise — mirrors _embedding_for's fallback for _apply_flop.
#Without this, a node whose fixed-position embedding has gone invalid (e.g. an
#earlier flop made a face concave under those coordinates) would raise inside
#compute_dual and silently end up with mu=0 and no dual file instead of a real
#answer. g is reachable from a planar graph via flops, so it's always planar in the
#abstract, meaning the no-positions fallback always succeeds.
def _compute_dual_with_fallback(
    g: Graph, filename: str, directory: str | Path, positions: Positions | None
) -> Path:
    if positions is not None and g.planar_embedding(positions) is False:
        positions = None
    return g.compute_dual(filename, directory, positions=positions)


#Overlay `positions` (when given) onto g's node attrs as x/y before it's saved, so
#every graph registered while building a search space or flop tree carries the same
#on-screen layout the whole build was actually anchored to — a flop never adds,
#removes, or moves a node, only swaps one diamond's diagonal, so the positions
#describing the root graph describe every graph reachable from it too, and are
#guaranteed (unlike a node's stored x/y from its own saved file, which may have since
#gone stale relative to what's on screen) to be a valid embedding for it. Returns g
#unchanged when positions is None, leaving whatever x/y its nodes' attrs already have
#(e.g. propagated from the original graph's own saved file via _apply_flop's
#unconditional **node.attrs copy) as the fallback.
def _with_positions(g: Graph, positions: Positions | None) -> Graph:
    if positions is None:
        return g
    out = Graph()
    for node in g.nodes():
        attrs = dict(node.attrs)
        if node.id in positions:
            attrs["x"], attrs["y"] = positions[node.id]
        out.add_node(node.id, node.label, **attrs)
    for edge in g.edges():
        out.add_edge(edge.source, edge.target, edge.label_a, edge.label_b, **edge.attrs)
    return out


#Build the flop search space rooted at initial_graph and save it to directory/name/.
#
#Each unique (up to planar_similar — same structure and edge label pairs, regardless
#of node labels) graph reachable via flops becomes a node in the search graph. When a
#flopped graph matches an already-seen node, an edge is drawn to that node instead of
#creating a new one.
#
#Layout inside directory/name/:
#  Graphs/<n>.json  — the planar graph for search-node n
#  Dual/<n>.json    — its precomputed dual
#  search.json      — the search graph itself (nodes are integer indices)
#
#positions, when given, is the embedding initial_graph was viewed at (e.g. the Toric
#viewer's current on-screen layout). A flop never adds, removes, or moves a node — it
#only swaps which diagonal is present in one diamond — so the same positions describe
#every graph reachable in the search; passing them through to _apply_flop and
#compute_dual keeps every node's diamond identification and dual face structure
#anchored to that one real embedding instead of an arbitrary combinatorial choice made
#fresh (and inconsistently) at each step.
#
#max_nodes caps exploration to avoid runaway searches: once reaching it would require
#registering another node, the BFS stops immediately (rather than draining the rest of
#the queue) and the saved search.json is marked with a top-level "capped": true so
#callers can tell the result is incomplete.
#
#should_stop, when given, is polled once per BFS queue item (same granularity as the
#max_nodes check) so a caller running this on a background thread (see server.py's
#FlopsBuildJob) can request cooperative cancellation. Unlike capping, a stopped build
#writes no search.json at all -- there's nothing meaningful to mark "capped" or
#"complete" about a run the caller deliberately walked away from, and the absence of
#search.json is exactly what search_is_complete already treats as "not done", so the
#caller can just delete the partial Graphs/Dual files and retry later without any
#special-casing here.
def build_search_space(
    initial_graph: Graph,
    name: str,
    directory: str | Path = SEARCH_DIR,
    max_nodes: int = 5000,
    positions: Positions | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Path:
    if initial_graph.planar_embedding() is False:
        raise ValueError("initial graph must be planar")

    root = Path(directory) / name
    graphs_dir = root / "Graphs"
    dual_dir   = root / "Dual"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    dual_dir.mkdir(parents=True, exist_ok=True)

    known: list[Graph] = []
    search = Graph()

    def _register(g: Graph) -> int:
        idx = len(known)
        known.append(g)
        _with_positions(g, positions).save(str(idx), graphs_dir)
        mu = 0
        try:
            dual_path = _compute_dual_with_fallback(g, str(idx), dual_dir, positions)
            mu = _max_matching_mu(json.loads(dual_path.read_text()))
        except ValueError:
            pass
        search.add_node(idx, mu)
        return idx

    #Two graphs count as the same search-space node if they're planar_similar: same
    #structure and edge label pairs, regardless of node labels. Node labels never
    #change across a search space (_apply_flop always copies them unchanged), so this
    #is strictly more permissive than the node-label-preserving planar_equal was here
    #before — it also recognizes states reached by a flop sequence that lands on the
    #same combinatorial, edge-labeled structure but via a different node-to-node
    #correspondence than the original, rather than only ones that preserve node
    #identity exactly.
    #
    #Every graph reaching this point is reachable via flops from initial_graph, which
    #is required to be planar above — a flop only swaps one diagonal, which always
    #preserves abstract planarity — so both sides are guaranteed planar already.
    #_similar_isomorphic skips re-verifying that on every comparison, unlike
    #planar_similar, which would otherwise redundantly re-run planarity testing on
    #`existing` once per comparison across this O(known) scan.
    def _find_existing(g: Graph) -> int | None:
        for i, existing in enumerate(known):
            if _similar_isomorphic(g, existing):
                return i
        return None

    _register(initial_graph)
    queue: deque[int] = deque([0])
    capped = False
    stopped = False

    while queue:
        if should_stop is not None and should_stop():
            stopped = True
            break
        idx = queue.popleft()
        for u, v in _find_floppable_edges(known[idx]):
            try:
                flopped = _apply_flop(known[idx], u, v, positions=positions)
            except ValueError:
                # embedding didn't actually describe a valid diamond here (see
                # _apply_flop) — skip this candidate rather than failing the whole build.
                continue
            match = _find_existing(flopped)
            if match is None:
                if len(known) >= max_nodes:
                    capped = True
                    break
                match = _register(flopped)
                queue.append(match)
            if not search.has_edge(idx, match):
                search.add_edge(idx, match, 0, 0)
        if capped:
            break

    if stopped:
        return root

    #"complete" marks a search space that ran to natural exhaustion (never capped) --
    #the Toric/Toric Multiview viewers check this before rebuilding on a later "Flops"
    #click, so they can offer to reuse it instead of always rebuilding from scratch.
    #Deliberately not set on a capped run (an incomplete result the caller explicitly
    #chose not to navigate to -- see server.py's flopsBtn handler), so a search space
    #that never finished never gets silently reused.
    search_path = search.save("search", root)
    data = json.loads(search_path.read_text())
    if capped:
        data["capped"] = True
    else:
        data["complete"] = True
    search_path.write_text(json.dumps(data, indent=2))
    return root


#Save g as search-node idx (graph + dual, mirroring _register in build_search_space)
#and return its mu. Shared by init_flop_tree and expand_flop_tree.
def _register_tree_node(
    g: Graph, idx: int, graphs_dir: Path, dual_dir: Path, positions: Positions | None
) -> int:
    _with_positions(g, positions).save(str(idx), graphs_dir)
    mu = 0
    try:
        dual_path = _compute_dual_with_fallback(g, str(idx), dual_dir, positions)
        mu = _max_matching_mu(json.loads(dual_path.read_text()))
    except ValueError:
        pass
    return mu


#Start a brand-new flop tree rooted at initial_graph, discarding any previous tree
#saved under directory/name. Unlike build_search_space, nothing beyond the root is
#generated here -- the tree is grown lazily, one flop at a time, via expand_flop_tree,
#since a flop tree (see there) has no guarantee of being finite the way the
#deduplicated search graph is.
#
#Layout inside directory/name/ mirrors build_search_space's:
#  Graphs/<n>.json  — the planar graph for tree-node n
#  Dual/<n>.json    — its precomputed dual
#  tree.json        — the tree itself: nodes (with parent/mu/depth), edges, and the
#                      BFS frontier state expand_flop_tree resumes from
#
#positions, when given, is the embedding initial_graph was viewed at (see
#build_search_space) and is persisted in tree.json so every later expand_flop_tree
#call keeps using the same one.
def init_flop_tree(
    initial_graph: Graph,
    name: str,
    directory: str | Path = TREE_DIR,
    positions: Positions | None = None,
) -> Path:
    if initial_graph.planar_embedding() is False:
        raise ValueError("initial graph must be planar")

    root = Path(directory) / name
    if root.is_dir():
        shutil.rmtree(root)
    graphs_dir = root / "Graphs"
    dual_dir   = root / "Dual"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    dual_dir.mkdir(parents=True, exist_ok=True)

    mu = _register_tree_node(initial_graph, 0, graphs_dir, dual_dir, positions)

    data = {
        "nodes": [{"id": 0, "parent": None, "mu": mu, "depth": 0}],
        "edges": [],
        "queue": [{"node": 0, "next_index": 0}],
        "next_id": 1,
        "positions": positions,
        "exhausted": False,
    }
    (root / "tree.json").write_text(json.dumps(data, indent=2))
    return root


#Grow an existing flop tree (previously started by init_flop_tree) by up to `count`
#new nodes, in global BFS order: the persisted queue tracks, for each not-yet-fully-
#expanded node, how many of its floppable edges have already been turned into
#children (next_index) -- a node is only dropped from the queue once every one of its
#floppable edges has been tried, so a node's children are always added consecutively
#before the BFS advances to the next node, matching classic level-order BFS even
#though each call only asks for a handful of new nodes rather than a whole level.
#
#Unlike build_search_space, this does not deduplicate against every previously-seen
#node -- a flop tree can be genuinely infinite (a diamond flipped back and forth
#forever keeps generating "new" states forever, and so can longer cycles through
#several diamonds), so full dedup would just silently rebuild the same bounded search
#graph the Flops button already produces. The only check applied is local and cheap: a
#candidate child is skipped (contributing neither a node nor an edge, and not counting
#against `count`) when it is planar_similar to its own grandparent -- i.e. when the
#flop would just undo the flop that created its parent. This prunes the single most
#common source of pointless churn (one diamond flip-flopping in place) without
#attempting the more expensive, and here deliberately avoided, full-history dedup.
#
#Returns {"nodes": [...new node dicts...], "edges": [...new edge dicts...],
#"exhausted": bool}; "exhausted" is true once the BFS frontier is empty (every
#reachable node's floppable edges have all been tried), meaning further calls will
#return no new nodes.
def expand_flop_tree(
    name: str, directory: str | Path = TREE_DIR, count: int = 1
) -> dict:
    root = Path(directory) / name
    graphs_dir = root / "Graphs"
    dual_dir   = root / "Dual"
    tree_path  = root / "tree.json"
    data = json.loads(tree_path.read_text())

    positions: Positions | None = data.get("positions")
    parent_of: dict[int, int | None] = {n["id"]: n["parent"] for n in data["nodes"]}
    depth_of:  dict[int, int]        = {n["id"]: n["depth"]  for n in data["nodes"]}
    queue: deque[dict] = deque(data["queue"])
    next_id = data["next_id"]

    added_nodes: list[dict] = []
    added_edges: list[dict] = []

    # Cache of the currently-front queue entry's graph/floppable-edges/grandparent —
    # a node stays at the front of the queue across many loop iterations (one per
    # floppable edge), so reloading these from disk on every iteration would redo the
    # same work repeatedly.
    cur_node_id = None
    cur_graph = None
    cur_floppable: list[tuple[Hashable, Hashable]] = []
    cur_grandparent_graph: Graph | None = None

    while len(added_nodes) < count and queue:
        entry = queue[0]
        node_id = entry["node"]
        if node_id != cur_node_id:
            cur_node_id = node_id
            cur_graph = Graph.load(str(node_id), graphs_dir)
            cur_floppable = _find_floppable_edges(cur_graph)
            grandparent_id = parent_of.get(node_id)
            cur_grandparent_graph = (
                Graph.load(str(grandparent_id), graphs_dir) if grandparent_id is not None else None
            )
        if entry["next_index"] >= len(cur_floppable):
            queue.popleft()
            continue
        u, v = cur_floppable[entry["next_index"]]
        entry["next_index"] += 1
        try:
            flopped = _apply_flop(cur_graph, u, v, positions=positions)
        except ValueError:
            continue

        if cur_grandparent_graph is not None and _similar_isomorphic(flopped, cur_grandparent_graph):
            continue

        new_id = next_id
        next_id += 1
        mu = _register_tree_node(flopped, new_id, graphs_dir, dual_dir, positions)
        depth = depth_of[node_id] + 1
        parent_of[new_id] = node_id
        depth_of[new_id] = depth

        added_nodes.append({"id": new_id, "parent": node_id, "mu": mu, "depth": depth})
        added_edges.append({"source": node_id, "target": new_id})
        queue.append({"node": new_id, "next_index": 0})

    data["nodes"].extend(added_nodes)
    data["edges"].extend(added_edges)
    data["queue"] = list(queue)
    data["next_id"] = next_id
    data["exhausted"] = not queue
    tree_path.write_text(json.dumps(data, indent=2))

    return {"nodes": added_nodes, "edges": added_edges, "exhausted": data["exhausted"]}


#Whether a saved search.json represents a *complete* (never-capped) search space --
#see build_search_space's "complete" flag. Shared by server.py's /status endpoint and
#compute_folder_stats below, so both agree on exactly what "fully built" means.
def search_is_complete(search_path: Path) -> bool:
    if not search_path.is_file():
        return False
    try:
        return bool(json.loads(search_path.read_text()).get("complete"))
    except json.JSONDecodeError:
        return False


#Every node's x/y from g's own saved attrs, or None if any node is missing one --
#planar_embedding needs a position for every node to build a rotation system, so a
#partial set is useless and left for the caller to treat as "no positions".
def positions_from_attrs(g: Graph) -> Positions | None:
    positions: Positions = {}
    for node in g.nodes():
        x, y = node.attrs.get("x"), node.attrs.get("y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return None
        positions[node.id] = (x, y)
    return positions


#μ for a single saved graph, computed against its own saved x/y layout when every node
#has one -- a graph that isn't 3-connected admits multiple combinatorially different
#embeddings, which can genuinely disagree on μ (different face structure -> different
#dual -> different maximum matching), so using the embedding the graph is actually
#*drawn* as, rather than an arbitrary one, is what makes this μ match what a viewer
#would show. Falls back to an arbitrary embedding (via _compute_dual_with_fallback)
#only when positions are missing or don't happen to embed g. The dual itself is
#written to a throwaway temp directory rather than the folder's real Duals/ --
#writing into Duals/ would silently replace a dual someone previously computed there
#from different (e.g. live on-screen) positions with this one.
def _graph_mu(g: Graph, name: str, tmp_dir: str | Path) -> int:
    dual_path = _compute_dual_with_fallback(g, name, tmp_dir, positions=positions_from_attrs(g))
    return _max_matching_mu(json.loads(dual_path.read_text()))


#Compute and persist the dual for every graph in graphs_dir into duals_dir -- the
#Toric Multiview "Build" popup's "Compute Duals" button. Each graph's own saved x/y
#(when complete) is used as the embedding, for the same reason _graph_mu prefers it
#over an arbitrary one; unlike _graph_mu this writes into the real duals_dir, since
#the whole point here is to leave the computed duals behind for later use rather than
#just reading off a matching size.
def compute_all_duals(graphs_dir: str | Path, duals_dir: str | Path) -> dict:
    graphs_dir = Path(graphs_dir)
    names = sorted(f.stem for f in graphs_dir.glob("*.json")) if graphs_dir.exists() else []

    computed: list[str] = []
    failed: list[str] = []
    for name in names:
        g = Graph.load(name, graphs_dir)
        try:
            _compute_dual_with_fallback(g, name, duals_dir, positions=positions_from_attrs(g))
            computed.append(name)
        except ValueError:
            failed.append(name)

    return {"computed": computed, "failed": failed}


#A graph's optional "removed_neg1_neg1_edges" top-level field (see the TT4v2-style
#variant generation) -- not part of the Graph model itself (Graph.load/save only ever
#read/write "nodes"/"edges"), so read straight from the raw file. 0 when absent or
#unreadable, so callers can add it into a μ unconditionally.
def _removed_neg1_neg1_count(graphs_dir: str | Path, name: str) -> int:
    path = (Path(graphs_dir) / name).with_suffix(".json")
    try:
        value = json.loads(path.read_text()).get("removed_neg1_neg1_edges")
    except (OSError, json.JSONDecodeError):
        return 0
    return value if isinstance(value, int) else 0


#Folder-wide μ statistics for the Toric Multiview "Stats" button.
#
#Every μ below is *accounted*: a graph's own "removed_neg1_neg1_edges" (when present)
#is added directly into its μ before comparing, since removing one of those edges is
#treated as "as good as" one more matched edge would have been. Ties on the accounted
#value are broken toward the smallest removed_neg1_neg1_edges -- the graph(s) that
#needed the least help from that adjustment to reach the max are reported over ones
#that needed more, even though their accounted values are equal.
#
#max_mu / max_mu_names: the largest accounted μ across every planar graph in
#graphs_dir, or (None, []) if graphs_dir has no planar graph.
#
#flops_complete: whether every graph in graphs_dir currently has a complete flop
#search space in search_dir. max_mu_flops / max_mu_flops_names mirror max_mu but scan
#every node's already-computed μ (search.json's node "label") across every graph
#that currently *does* have a complete search space, instead of recomputing anything
#-- each node's accounted μ uses its *root* graph's removed_neg1_neg1_edges, since a
#flop only swaps a diagonal and never touches which of the original 8 boundary edges
#were removed to build that root. Unlike flops_complete itself, max_mu_flops does NOT
#require every graph to be done: it's the best answer available from whatever's been
#computed so far (None if nothing has), so the Toric Multiview Build popup can show a
#real, if provisional, number while a folder-wide build is still in progress instead
#of nothing at all -- the caller is expected to still surface flops_complete (e.g. as
#a warning) so that provisional number isn't mistaken for the final one.
def compute_folder_stats(graphs_dir: str | Path, search_dir: str | Path) -> dict:
    graphs_dir = Path(graphs_dir)
    search_dir = Path(search_dir)
    names = sorted(f.stem for f in graphs_dir.glob("*.json")) if graphs_dir.exists() else []

    max_mu: int | None = None
    max_mu_key: tuple[int, int] | None = None  # (accounted μ, -removed_count)
    max_mu_names: list[str] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for name in names:
            try:
                mu = _graph_mu(Graph.load(name, graphs_dir), name, tmp_dir)
            except ValueError:
                continue  # not planar; μ isn't defined
            removed_count = _removed_neg1_neg1_count(graphs_dir, name)
            accounted = mu + removed_count
            key = (accounted, -removed_count)
            if max_mu_key is None or key > max_mu_key:
                max_mu_key, max_mu, max_mu_names = key, accounted, [name]
            elif key == max_mu_key:
                max_mu_names.append(name)

    flops_complete = bool(names) and all(
        search_is_complete(search_dir / name / "search.json") for name in names
    )

    max_mu_flops: int | None = None
    max_mu_flops_key: tuple[int, int] | None = None
    max_mu_flops_names: list[str] = []
    for name in names:
        search_path = search_dir / name / "search.json"
        if not search_is_complete(search_path):
            continue  # this graph's search space isn't done yet; skip it for now
        removed_count = _removed_neg1_neg1_count(graphs_dir, name)
        data = json.loads(search_path.read_text())
        for node in data["nodes"]:
            accounted = node["label"] + removed_count
            key = (accounted, -removed_count)
            if max_mu_flops_key is None or key > max_mu_flops_key:
                max_mu_flops_key, max_mu_flops = key, accounted
                max_mu_flops_names = [name]
            elif key == max_mu_flops_key and name not in max_mu_flops_names:
                max_mu_flops_names.append(name)

    return {
        "max_mu": max_mu,
        "max_mu_names": max_mu_names,
        "flops_complete": flops_complete,
        "max_mu_flops": max_mu_flops,
        "max_mu_flops_names": max_mu_flops_names,
    }
