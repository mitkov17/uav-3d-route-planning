import heapq
import numpy as np


# ---------- Environment (same style as your other modules) ----------

# def create_environment():
#     """
#     Return bounds, obstacles, start, goal in the same shape you already use.
#     bounds: [[xmin,xmax],[ymin,ymax],[zmin,zmax]]
#     obstacles: array of cuboids [xmin,ymin,zmin,xmax,ymax,zmax]
#     start/goal: [x,y,z]
#     """
#     bounds = np.array([[0, 50], [0, 50], [0, 10]])
#
#     # You can reuse EXACT obstacles from your benchmark external env
#     obstacles = np.array([
#         [20, 20, 0, 25, 25, 10],
#         [30, 15, 0, 35, 20, 10],
#         [10, 30, 0, 15, 35, 10],
#         [5, 15, 0, 8, 40, 8],
#         [25, 35, 2, 30, 45, 7],
#         [35, 25, 0, 45, 28, 6],
#         [15, 5, 0, 35, 8, 5],
#         [40, 35, 0, 43, 45, 9],
#         [18, 18, 6, 22, 22, 10],
#         [28, 28, 4, 32, 32, 8],
#         [12, 25, 3, 16, 28, 7],
#         [38, 12, 2, 42, 16, 6],
#     ])
#
#     start = [10, 10, 2]
#     goal = [40, 30, 5]
#     return bounds, obstacles, np.array(start, dtype=int), np.array(goal, dtype=int)

def create_environment():
    """
    Advanced environment 100x100 with communication zones and reconnection points
    """

    # 🔥 Новые bounds (100x100)
    bounds = np.array([[0, 100], [0, 100], [0, 10]])

    # 🔴 Препятствия
    obstacles = np.array([
        [30, 20, 0, 40, 35, 10],
        [60, 60, 0, 75, 75, 10],
        [70, 20, 0, 85, 40, 10],
        [20, 70, 0, 35, 85, 10],
    ])

    # 🟢 Зоны связи (communication zones)
    communication_zones = np.array([
        [10, 10, 0, 20, 20, 10],
        [45, 45, 0, 55, 55, 10],
        [80, 80, 0, 90, 90, 10],
    ])

    # 🔵 Точки реконекции (boundary points)
    reconnection_points = np.array([
        [15, 10, 5],
        [50, 45, 5],
        [85, 80, 5],
    ])

    start = np.array([5, 5, 2])
    goal = np.array([95, 95, 5])

    return bounds, obstacles, start, goal

# ---------- A* 3D implementation ----------

# 26-neighborhood moves (including diagonals in 3D)
_NEIGHBORS_26 = [(dx, dy, dz)
                 for dx in (-1, 0, 1)
                 for dy in (-1, 0, 1)
                 for dz in (-1, 0, 1)
                 if not (dx == 0 and dy == 0 and dz == 0)]


def _heuristic(a, b):
    # Euclidean heuristic works well with diagonal moves
    return float(np.linalg.norm(a - b))


def _in_bounds(p, shape):
    x, y, z = p
    return (0 <= x < shape[0]) and (0 <= y < shape[1]) and (0 <= z < shape[2])


def _build_occupancy_grid(bounds, obstacles):
    """
    Build a binary occupancy grid (True = free, False = blocked).
    Grid resolution: 1 unit per cell.
    bounds used only for size: [0..50), [0..50), [0..10)
    """
    # Interpret bounds as continuous, but grid indices as integers
    x_size = int(bounds[0][1] - bounds[0][0])
    y_size = int(bounds[1][1] - bounds[1][0])
    z_size = int(bounds[2][1] - bounds[2][0])

    grid = np.ones((x_size, y_size, z_size), dtype=bool)

    # Mark cuboids as blocked. We treat [min, max] as continuous;
    # for grid indices we block cells with i in [ceil(min), floor(max)-1] style.
    for (xmin, ymin, zmin, xmax, ymax, zmax) in obstacles:
        xi0 = max(0, int(np.floor(xmin)))
        yi0 = max(0, int(np.floor(ymin)))
        zi0 = max(0, int(np.floor(zmin)))

        xi1 = min(x_size, int(np.ceil(xmax)))
        yi1 = min(y_size, int(np.ceil(ymax)))
        zi1 = min(z_size, int(np.ceil(zmax)))

        grid[xi0:xi1, yi0:yi1, zi0:zi1] = False

    return grid


def _reconstruct_path(came_from, current):
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return np.array(path, dtype=float)


def path_planning(bounds=None, obstacles=None, start=None, goal=None, seed=None):
    """
    Entry point for benchmark.
    Returns np.array of points shape (N,3) or None.
    Allows external environment and custom start/goal.
    """
    if bounds is None or obstacles is None or start is None or goal is None:
        bounds, obstacles, start, goal = create_environment()

    bounds = np.array(bounds, dtype=float)
    obstacles = np.array(obstacles, dtype=float)
    start = np.array(start, dtype=float)
    goal = np.array(goal, dtype=float)

    occ = _build_occupancy_grid(bounds, obstacles)

    shape = occ.shape

    # Validate start/goal
    s = tuple(int(v) for v in start)
    g = tuple(int(v) for v in goal)

    if not _in_bounds(s, shape) or not _in_bounds(g, shape):
        return None
    if not occ[s] or not occ[g]:
        return None

    # A* structures
    open_heap = []
    heapq.heappush(open_heap, (0.0, 0.0, s))  # (f, g, node)

    came_from = {}
    g_score = {s: 0.0}

    closed = set()

    while open_heap:
        f, g_curr, current = heapq.heappop(open_heap)

        if current in closed:
            continue
        closed.add(current)

        if current == g:
            return _reconstruct_path(came_from, current)

        cx, cy, cz = current
        current_vec = np.array([cx, cy, cz], dtype=float)

        for dx, dy, dz in _NEIGHBORS_26:
            nx, ny, nz = cx + dx, cy + dy, cz + dz
            neighbor = (nx, ny, nz)

            if not _in_bounds(neighbor, shape):
                continue
            if not occ[neighbor]:
                continue
            if neighbor in closed:
                continue

            step_cost = float(np.linalg.norm([dx, dy, dz]))  # 1, sqrt(2), sqrt(3)
            tentative_g = g_score[current] + step_cost

            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g

                h = _heuristic(np.array(neighbor, dtype=float), np.array(g, dtype=float))
                f_new = tentative_g + h
                heapq.heappush(open_heap, (f_new, tentative_g, neighbor))

    return None
