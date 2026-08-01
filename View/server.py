from __future__ import annotations

import json
import shutil
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

VIEW_DIR = Path(__file__).parent
sys.path.insert(0, str(VIEW_DIR.parent))
from graph import Graph, max_cardinality_matching  # noqa: E402
from search import (  # noqa: E402
    build_search_space,
    compute_all_duals,
    compute_folder_stats,
    expand_flop_tree,
    init_flop_tree,
    positions_from_attrs,
    search_is_complete,
)

GRAPHS_DIR = VIEW_DIR.parent / "Graphs"
DUALS_DIR  = VIEW_DIR.parent / "Duals"
SEARCH_DIR = VIEW_DIR.parent / "Search"
TREE_DIR   = VIEW_DIR.parent / "Tree"
MULTI_DIR  = VIEW_DIR.parent / "Multi"
INDEX_FILE       = VIEW_DIR / "index.html"
CREATE_FILE      = VIEW_DIR / "create.html"
EDITOR_FILE      = VIEW_DIR / "editor.html"
TORIC_FILE       = VIEW_DIR / "toric.html"
CREATE_TORIC_FILE  = VIEW_DIR / "create-toric.html"
EDITOR_TORIC_FILE  = VIEW_DIR / "editor-toric.html"
TORIC_MULTI_FILE = VIEW_DIR / "toric-multi.html"
FLOPS_FILE       = VIEW_DIR / "flops.html"
FLOPS_TREE_FILE  = VIEW_DIR / "flops-tree.html"
PORT = 8765


#Runs "Compute Flops" (Toric Multiview's Build popup) for one Multi/<folder> on a
#background thread, independent of any HTTP request -- it keeps making progress (and
#stays queryable/stoppable) even if the popup that started it is closed, per the
#Toric Multiview design: the job belongs to the folder, not the browser tab.
#
#Resumes rather than restarts: on each run it walks every graph in the folder, skips
#ones that already have a *complete* search space (search_is_complete), and rebuilds
#the rest from scratch -- so a previous Stop, crash, or partial run never blocks
#progress, it just means those graphs' turn comes around again.
class FlopsBuildJob:
    def __init__(self, graphs_dir: Path, search_dir: Path) -> None:
        self.graphs_dir = graphs_dir
        self.search_dir = search_dir
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.running = False
        self.current: str | None = None
        self.last_completed: str | None = None
        self.stop_requested = False
        self.skip_requested = False
        self.done = False

    def start(self) -> None:
        with self._lock:
            if self.running:
                return
            self.running = True
            self.stop_requested = False
            self.skip_requested = False
            self.done = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self.stop_requested = True

    #Abort whichever graph is currently building without halting the rest of the job
    #-- _run notices the abort the same way it notices a full Stop (should_stop trips,
    #build_search_space returns with no search.json, the partial state gets deleted),
    #but only Stop's flag causes the outer loop to break afterward.
    def skip(self) -> None:
        with self._lock:
            if self.running:
                self.skip_requested = True

    def status(self) -> dict:
        with self._lock:
            return {
                "running": self.running,
                "current": self.current,
                "last_completed": self.last_completed,
                "done": self.done,
            }

    #Passed to build_search_space as should_stop -- aborts the graph currently
    #building for *either* reason. The outer loop in _run is what actually
    #distinguishes "stop the whole job" from "just move on to the next graph".
    def _should_abort_current(self) -> bool:
        with self._lock:
            return self.stop_requested or self.skip_requested

    def _run(self) -> None:
        names = sorted(f.stem for f in self.graphs_dir.glob("*.json")) if self.graphs_dir.exists() else []
        for name in names:
            with self._lock:
                if self.stop_requested:
                    break
                #Clear any skip left over from the previous graph's abort before this
                #one starts, so it doesn't immediately abort too.
                self.skip_requested = False

            search_root = self.search_dir / name
            if search_is_complete(search_root / "search.json"):
                continue
            #Discard any stale partial state from an earlier interrupted/failed
            #attempt before starting this graph fresh.
            if search_root.is_dir():
                shutil.rmtree(search_root)

            with self._lock:
                self.current = name
            try:
                g = Graph.load(name, self.graphs_dir)
                build_search_space(
                    g, name, self.search_dir,
                    positions=positions_from_attrs(g),
                    should_stop=self._should_abort_current,
                )
            except Exception:
                pass  # this graph stays incomplete; a later run will retry it

            finished = (search_root / "search.json").is_file()
            if not finished and search_root.is_dir():
                #Stopped, skipped, or errored out -- none of these leave anything
                #worth keeping (see build_search_space's should_stop contract).
                shutil.rmtree(search_root)
            with self._lock:
                self.current = None
                if finished:
                    self.last_completed = name
                stop_now = self.stop_requested
                self.skip_requested = False

            if stop_now:
                break

        with self._lock:
            self.running = False
            self.current = None
            self.done = True


#One job per Multi/<folder>, keyed by folder name, so independently-built folders
#(e.g. two tabs on two different folders) never contend with each other.
_flops_build_jobs: dict[str, FlopsBuildJob] = {}
_flops_build_jobs_lock = threading.Lock()


def _get_flops_build_job(multi: str, graphs_dir: Path, search_dir: Path) -> FlopsBuildJob:
    with _flops_build_jobs_lock:
        job = _flops_build_jobs.get(multi)
        if job is None:
            job = FlopsBuildJob(graphs_dir, search_dir)
            _flops_build_jobs[multi] = job
        return job


class Handler(BaseHTTPRequestHandler):
    #Silence the default request logging.
    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        multi = query.get("multi", [None])[0]
        if path == "/":
            self._serve_file(INDEX_FILE, "text/html")
        elif path == "/create":
            self._serve_file(CREATE_FILE, "text/html")
        elif path == "/editor":
            self._serve_file(EDITOR_FILE, "text/html")
        elif path == "/toric":
            self._serve_file(TORIC_FILE, "text/html")
        elif path == "/create-toric":
            self._serve_file(CREATE_TORIC_FILE, "text/html")
        elif path == "/editor-toric":
            self._serve_file(EDITOR_TORIC_FILE, "text/html")
        elif path == "/toric-multi":
            self._serve_file(TORIC_MULTI_FILE, "text/html")
        elif path == "/api/multi-folders":
            self._serve_multi_folders()
        elif path == "/api/stats":
            self._serve_stats(multi)
        elif path == "/api/build-flops-status":
            self._serve_build_flops_status(multi)
        elif path == "/api/graphs":
            planar_only = query.get("planar", ["0"])[0] == "1"
            self._serve_graph_list(planar_only, multi)
        elif path.startswith("/api/graphs/"):
            self._serve_graph(path.removeprefix("/api/graphs/"), multi)
        elif path == "/flops":
            self._serve_file(FLOPS_FILE, "text/html")
        elif path == "/flops-tree":
            self._serve_file(FLOPS_TREE_FILE, "text/html")
        elif path.startswith("/api/search/"):
            self._route_search(path.removeprefix("/api/search/"), multi)
        elif path.startswith("/api/tree/"):
            self._route_tree_get(path.removeprefix("/api/tree/"), multi)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        multi = parse_qs(parsed.query).get("multi", [None])[0]
        if path == "/api/save":
            self._save_graph()
        elif path == "/api/check-planar":
            self._check_planar()
        elif path == "/api/match":
            self._max_matching()
        elif path == "/api/build-duals":
            self._build_duals(multi)
        elif path == "/api/build-flops-start":
            self._build_flops_start(multi)
        elif path == "/api/build-flops-stop":
            self._build_flops_stop(multi)
        elif path == "/api/build-flops-skip":
            self._build_flops_skip(multi)
        elif path.startswith("/api/duals/"):
            self._serve_dual_with_positions(path.removeprefix("/api/duals/"), multi)
        elif path.startswith("/api/search/"):
            self._rebuild_search(path.removeprefix("/api/search/"), multi)
        elif path.startswith("/api/tree/"):
            self._route_tree_post(path.removeprefix("/api/tree/"), multi)
        else:
            self.send_error(404)

    def do_DELETE(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path.startswith("/api/graphs/"):
            self._delete_graph(path.removeprefix("/api/graphs/"))
        else:
            self.send_error(404)

    def _serve_file(self, path: Path, content_type: str) -> None:
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    #Resolve which Graphs/Duals/Search/Tree directories a request should read/write.
    #`multi`, when given, is a folder name under Multi/ -- Toric Multiview passes it on
    #every request so the whole page (graph list, duals, flop search space, flop tree)
    #operates against that folder's own copies instead of the global ones every other
    #view uses. Returns None if `multi` doesn't resolve to a real folder inside Multi/
    #(including a missing folder or a path-traversal attempt like "../x"), so callers
    #can 404 instead of silently reading/writing outside Multi/.
    def _scoped_dirs(self, multi: str | None) -> tuple[Path, Path, Path, Path] | None:
        if not multi:
            return GRAPHS_DIR, DUALS_DIR, SEARCH_DIR, TREE_DIR
        root = (MULTI_DIR / multi).resolve()
        if MULTI_DIR.resolve() not in root.parents or not root.is_dir():
            return None
        return root / "Graphs", root / "Duals", root / "Search", root / "Tree"

    def _serve_multi_folders(self) -> None:
        names = (d.name for d in MULTI_DIR.iterdir() if d.is_dir()) if MULTI_DIR.exists() else []
        self._serve_json(sorted(names))

    def _serve_graph_list(self, planar_only: bool, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir = dirs[0]
        names = (f.stem for f in graphs_dir.glob("*.json")) if graphs_dir.exists() else []
        if planar_only:
            names = (name for name in names if Graph.load(name, graphs_dir).planar_embedding() is not False)
        self._serve_json(sorted(names, reverse=True))

    def _serve_graph(self, name: str, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir = dirs[0]
        path = (graphs_dir / name).with_suffix(".json")
        if not path.is_file() or graphs_dir.resolve() not in path.resolve().parents:
            self.send_error(404)
            return
        self._serve_json(json.loads(path.read_text()))

    #Compute the dual using the caller's current on-screen node positions, so the
    #planar embedding (and therefore the face structure) matches what the viewer is
    #actually displaying instead of an arbitrary embedding choice. Without real
    #positions, graphs with a 2-vertex cut (a corner attached to the rest of the graph
    #through only two shared vertices) admit multiple combinatorially different
    #embeddings, and an arbitrary one can merge/split faces in a way that doesn't match
    #the layout on screen.
    def _serve_dual_with_positions(self, name: str, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir, duals_dir, _, _ = dirs
        graph_path = (graphs_dir / name).with_suffix(".json")
        if not graph_path.is_file() or graphs_dir.resolve() not in graph_path.resolve().parents:
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length)) if length else {}
        raw_positions = payload.get("positions") or {}

        graph = Graph.load(name, graphs_dir)
        #JSON object keys are always strings, so raw_positions is keyed by str(node_id)
        #even when the graph's real node ids are ints (e.g. 0, 1, 2, ...) — translate
        #back to the graph's actual id type before looking anything up by node id.
        id_by_str = {str(node.id): node.id for node in graph.nodes()}
        positions = {
            id_by_str[node_id]: tuple(xy) for node_id, xy in raw_positions.items() if node_id in id_by_str
        } or None
        try:
            dual_path = graph.compute_dual(name, duals_dir, positions=positions)
        except ValueError:
            self.send_error(400)
            return
        self._serve_json(json.loads(dual_path.read_text()))

    def _route_search(self, rest: str, multi: str | None) -> None:
        parts = rest.split("/")
        name = parts[0]
        if len(parts) == 1:
            self._serve_search(name, multi)
        elif len(parts) == 2 and parts[1] == "status":
            self._search_status(name, multi)
        elif len(parts) == 3 and parts[1] == "graphs":
            self._serve_search_item(name, parts[2], "Graphs", multi)
        elif len(parts) == 3 and parts[1] == "duals":
            self._serve_search_item(name, parts[2], "Dual", multi)
        else:
            self.send_error(404)

    #Report whether a *complete* (never-capped) search space already exists for `name`,
    #without triggering a build the way GET /api/search/<name> does when one's missing
    #-- the Flops button calls this first so it can offer to reuse an existing search
    #space instead of always rebuilding, but only when that existing one actually ran
    #to completion (see build_search_space's "complete" flag).
    def _search_status(self, name: str, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        search_dir = dirs[2]
        self._serve_json({"complete": search_is_complete(search_dir / name / "search.json")})

    #Folder-wide μ stats for the Toric Multiview "Stats" button -- see
    #compute_folder_stats for what's actually computed.
    def _serve_stats(self, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir, _, search_dir, _ = dirs
        self._serve_json(compute_folder_stats(graphs_dir, search_dir))

    #Toric Multiview's Build popup: "Compute Duals" runs synchronously (duals are fast
    #enough per-graph not to need progress/cancellation) and returns once every graph
    #in the folder has been attempted.
    def _build_duals(self, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir, duals_dir, _, _ = dirs
        self._serve_json(compute_all_duals(graphs_dir, duals_dir))

    #"Compute Flops": starts (or, if already running, no-ops and just reports status
    #on) a FlopsBuildJob for this folder. Returns immediately -- the client polls
    #_serve_build_flops_status for progress instead of waiting on this request.
    def _build_flops_start(self, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir, _, search_dir, _ = dirs
        job = _get_flops_build_job(multi, graphs_dir, search_dir)
        job.start()
        self._serve_json(job.status())

    #Requests that the folder's running FlopsBuildJob stop. The job itself notices
    #this (see FlopsBuildJob._run) and finishes cleaning up asynchronously -- the
    #client keeps polling status until "running" goes false rather than assuming this
    #response means it already has.
    def _build_flops_stop(self, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir, _, search_dir, _ = dirs
        job = _get_flops_build_job(multi, graphs_dir, search_dir)
        job.stop()
        self._serve_json(job.status())

    #Aborts and discards whichever graph the folder's running FlopsBuildJob is
    #currently on, then lets it move straight to the next one -- unlike Stop, the job
    #keeps running afterward. The skipped graph stays incomplete, so a later
    #Compute Flops run will retry it just like any other unfinished graph.
    def _build_flops_skip(self, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir, _, search_dir, _ = dirs
        job = _get_flops_build_job(multi, graphs_dir, search_dir)
        job.skip()
        self._serve_json(job.status())

    def _serve_build_flops_status(self, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir, _, search_dir, _ = dirs
        job = _get_flops_build_job(multi, graphs_dir, search_dir)
        self._serve_json(job.status())

    def _serve_search(self, name: str, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir, _, search_dir, _ = dirs
        search_path = search_dir / name / "search.json"
        if not search_path.is_file():
            graph_path = (graphs_dir / name).with_suffix(".json")
            if not graph_path.is_file():
                self.send_error(404)
                return
            try:
                build_search_space(Graph.load(name, graphs_dir), name, search_dir)
            except Exception:
                self.send_error(500)
                return
        self._serve_json(json.loads(search_path.read_text()))

    #Rebuild the search space from scratch using the caller's current on-screen node
    #positions (mirrors _serve_dual_with_positions), so every graph discovered during
    #the flop search gets its diamonds identified and its dual computed against the
    #real embedding the graph was viewed at instead of an arbitrary one picked fresh
    #(and potentially inconsistently) at each step. Any previously-built search space
    #for this name is discarded rather than reused, since it may have been built
    #against a different (or no) embedding.
    def _rebuild_search(self, name: str, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir, _, search_dir, _ = dirs
        graph_path = (graphs_dir / name).with_suffix(".json")
        if not graph_path.is_file() or graphs_dir.resolve() not in graph_path.resolve().parents:
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length)) if length else {}
        raw_positions = payload.get("positions") or {}

        root_graph = Graph.load(name, graphs_dir)
        #JSON object keys are always strings, so raw_positions is keyed by str(node_id)
        #even when the graph's real node ids are ints — translate back to the graph's
        #actual id type before looking anything up by node id.
        id_by_str = {str(node.id): node.id for node in root_graph.nodes()}
        positions = {
            id_by_str[node_id]: tuple(xy) for node_id, xy in raw_positions.items() if node_id in id_by_str
        } or None

        search_root = search_dir / name
        if search_root.is_dir():
            shutil.rmtree(search_root)
        try:
            build_search_space(root_graph, name, search_dir, positions=positions)
        except Exception:
            self.send_error(500)
            return
        self._serve_json(json.loads((search_root / "search.json").read_text()))

    def _serve_search_item(self, name: str, stem: str, subfolder: str, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        search_dir = dirs[2]
        path = (search_dir / name / subfolder / stem).with_suffix(".json")
        if not path.is_file():
            self.send_error(404)
            return
        self._serve_json(json.loads(path.read_text()))

    def _route_tree_get(self, rest: str, multi: str | None) -> None:
        parts = rest.split("/")
        name = parts[0]
        if len(parts) == 1:
            self._serve_tree(name, multi)
        elif len(parts) == 3 and parts[1] == "graphs":
            self._serve_tree_item(name, parts[2], "Graphs", multi)
        elif len(parts) == 3 and parts[1] == "duals":
            self._serve_tree_item(name, parts[2], "Dual", multi)
        else:
            self.send_error(404)

    #Serve a previously-started flop tree's current state as-is, without growing it —
    #unlike _serve_search, there's no implicit "build on first request" here, since the
    #Flop Tree viewer explicitly asks the user whether to continue an existing tree or
    #start fresh (via POST) before it ever calls this.
    def _serve_tree(self, name: str, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        tree_dir = dirs[3]
        tree_path = tree_dir / name / "tree.json"
        if not tree_path.is_file():
            self.send_error(404)
            return
        self._serve_json(json.loads(tree_path.read_text()))

    def _serve_tree_item(self, name: str, stem: str, subfolder: str, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        tree_dir = dirs[3]
        path = (tree_dir / name / subfolder / stem).with_suffix(".json")
        if not path.is_file():
            self.send_error(404)
            return
        self._serve_json(json.loads(path.read_text()))

    def _route_tree_post(self, rest: str, multi: str | None) -> None:
        parts = rest.split("/")
        name = parts[0]
        if len(parts) == 1:
            self._init_tree(name, multi)
        elif len(parts) == 2 and parts[1] == "expand":
            self._expand_tree(name, multi)
        elif len(parts) == 2 and parts[1] == "reset":
            self._reset_tree(name, multi)
        else:
            self.send_error(404)

    #Start a brand-new flop tree for `name`, discarding any previous one, using the
    #caller's current on-screen positions (mirrors _rebuild_search) so the embedding
    #used to identify diamonds and compute duals throughout the tree's growth matches
    #what the Toric viewer displayed when "Flop Tree" was pressed.
    def _init_tree(self, name: str, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir, _, _, tree_dir = dirs
        graph_path = (graphs_dir / name).with_suffix(".json")
        if not graph_path.is_file() or graphs_dir.resolve() not in graph_path.resolve().parents:
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length)) if length else {}
        raw_positions = payload.get("positions") or {}

        root_graph = Graph.load(name, graphs_dir)
        #JSON object keys are always strings, so raw_positions is keyed by str(node_id)
        #even when the graph's real node ids are ints — translate back to the graph's
        #actual id type before looking anything up by node id.
        id_by_str = {str(node.id): node.id for node in root_graph.nodes()}
        positions = {
            id_by_str[node_id]: tuple(xy) for node_id, xy in raw_positions.items() if node_id in id_by_str
        } or None

        try:
            init_flop_tree(root_graph, name, tree_dir, positions=positions)
        except Exception:
            self.send_error(500)
            return
        self._serve_json(json.loads((tree_dir / name / "tree.json").read_text()))

    #Reset a flop tree back to just its original root node, discarding every node/edge
    #grown since (init_flop_tree's rmtree already deletes the whole directory tree --
    #Graphs/, Dual/, and tree.json -- before recreating just the root). Reuses the
    #embedding already stored in the existing tree.json rather than requiring the
    #caller to resupply positions, since by the time someone is looking at a grown
    #tree and hits Reset, the on-screen node positions belong to this page's tree
    #layout, not to the original Toric-viewer embedding the tree was built against.
    def _reset_tree(self, name: str, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        graphs_dir, _, _, tree_dir = dirs
        graph_path = (graphs_dir / name).with_suffix(".json")
        if not graph_path.is_file() or graphs_dir.resolve() not in graph_path.resolve().parents:
            self.send_error(404)
            return
        tree_path = tree_dir / name / "tree.json"
        positions = None
        if tree_path.is_file():
            positions = json.loads(tree_path.read_text()).get("positions")
        try:
            init_flop_tree(Graph.load(name, graphs_dir), name, tree_dir, positions=positions)
        except Exception:
            self.send_error(500)
            return
        self._serve_json(json.loads((tree_dir / name / "tree.json").read_text()))

    def _expand_tree(self, name: str, multi: str | None) -> None:
        dirs = self._scoped_dirs(multi)
        if dirs is None:
            self.send_error(404)
            return
        tree_dir = dirs[3]
        tree_path = tree_dir / name / "tree.json"
        if not tree_path.is_file():
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length)) if length else {}
        count = int(payload.get("count", 1))
        try:
            result = expand_flop_tree(name, tree_dir, count=count)
        except Exception:
            self.send_error(500)
            return
        self._serve_json(result)

    def _serve_json(self, data) -> None:
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    #Persist each node's x/y (when the Editor/New-graph page sent them) into its attrs,
    #so Toric/Toric Multiview can seed a graph's initial on-screen layout from wherever
    #it was last arranged in the editor instead of a random scatter -- purely a
    #starting point for that page's own spring physics to then take over from, not a
    #frozen layout.
    def _save_graph(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length))
        graph = Graph()
        for node in payload["nodes"]:
            attrs = {}
            if isinstance(node.get("x"), (int, float)) and isinstance(node.get("y"), (int, float)):
                attrs = {"x": node["x"], "y": node["y"]}
            graph.add_node(node["id"], node["label"], **attrs)
        for edge in payload["edges"]:
            graph.add_edge(edge["source"], edge["target"], edge["label_a"], edge["label_b"])
        path = graph.save(payload.get("filename") or None)
        self._serve_json({"filename": path.stem})

    def _check_planar(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length))
        graph = Graph()
        for node in payload["nodes"]:
            graph.add_node(node["id"], node["label"])
        for edge in payload["edges"]:
            graph.add_edge(edge["source"], edge["target"], edge["label_a"], edge["label_b"])
        self._serve_json({"planar": graph.planar_embedding() is not False})

    def _max_matching(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length))
        matching = max_cardinality_matching(tuple(edge) for edge in payload["edges"])
        self._serve_json({"matching": [list(edge) for edge in matching]})

    def _delete_graph(self, name: str) -> None:
        path = (GRAPHS_DIR / name).with_suffix(".json")
        if not path.is_file() or GRAPHS_DIR.resolve() not in path.resolve().parents:
            self.send_error(404)
            return
        path.unlink()
        self._serve_json({"deleted": name})


def main() -> None:
    server = ThreadingHTTPServer(("localhost", PORT), Handler)
    url = f"http://localhost:{PORT}/"
    print(f"Serving graphs from {GRAPHS_DIR} at {url}")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
