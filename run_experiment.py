"""
UAV 3D Route Detailing Experiment — CSV-driven batch
Algorithms: 3D A*, RRT*

Reads experiment_summary.csv (semicolon-separated). Each row is one experiment
run with a high-level route. Only edges flagged with obstacle hits are detailized;
obstacle-free edges keep their original 2 endpoints.

Outputs:
  - astar_rrt_output_summary.xlsx  (sheets: rout_Summary, Segment_Summary)
  - results/{test_id}/3D/detailed_route_3d_astar.json
  - results/{test_id}/3D/detailed_route_3d_rrt.json

Does NOT modify astar_3d.py or rrt_star.py.
"""

import csv
import json
import os
import sys
import time
import warnings

import numpy as np
import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import astar_3d
import rrt_star as rrt_module

warnings.filterwarnings('ignore')

# ── Configuration ────────────────────────────────────────────────────
CSV_PATH   = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'experiment_summary.csv')
MAPDIR     = os.path.join(HERE, 'test', 'map')
OUT        = os.path.join(HERE, 'results')
XLSX_PATH  = os.path.join(HERE, 'astar_rrt_output_summary.xlsx')

BOUNDS       = [[0, 100], [0, 100], [0, 20]]
CRUISE_SPEED = 10.0          # m/s, overridden per-row from CSV cruise_speed_mps
RRT_STEP     = 1.5
RRT_MAXITER  = 2500
RRT_GOALTHR  = 3.0
RRT_SEED     = 42

ALGOS = [('astar', '3D_A_star'), ('rrt', '3D_RRT_star')]


# ── Environment ──────────────────────────────────────────────────────

def load_maps():
    with open(os.path.join(MAPDIR, 'dangerous_environment.json')) as f:
        env = json.load(f)
    with open(os.path.join(MAPDIR, 'wifi_connection_map.json')) as f:
        wifi = json.load(f)
    # Accept any structure: look for a list of point dicts holding an RP id.
    points = wifi.get('wifi_points') or wifi.get('points') or []
    rp_dict = {}
    for p in points:
        pid = p.get('id') or p.get('node_id') or p.get('name')
        if pid:
            rp_dict[pid] = p
    return env, rp_dict


def build_obstacle_array(env):
    col_max, col_min = {}, {}
    obs_idx = env['columns'].index('obstacle') if 'columns' in env else 4
    for row in env['rows']:
        x, y, z = row[0], row[1], row[2]
        if row[obs_idx] == 1:
            if (x, y) not in col_min:
                col_min[(x, y)] = z
                col_max[(x, y)] = z
            else:
                col_min[(x, y)] = min(col_min[(x, y)], z)
                col_max[(x, y)] = max(col_max[(x, y)], z)
    return np.array([[x, y, col_min[(x, y)], x + 1, y + 1, col_max[(x, y)] + 1]
                     for (x, y) in col_max], dtype=float)


def build_occ(obstacles_arr):
    # occ[x,y,z] == True  ->  cell is FREE
    return astar_3d._build_occupancy_grid(np.array(BOUNDS, dtype=float), obstacles_arr)


def node_coords(nid, env, rp):
    if nid == 'S':
        s = env['start']
        return (float(s['x']), float(s['y']), float(s['z']))
    if nid == 'G':
        g = env['goal']
        return (float(g['x']), float(g['y']), float(g['z']))
    p = rp[nid]
    return (float(p['x']), float(p['y']), float(p['z']))


def snap(xyz, occ, radius=8):
    """Snap a coordinate to the nearest FREE grid cell (integer tuple)."""
    x0, y0, z0 = int(round(xyz[0])), int(round(xyz[1])), int(round(xyz[2]))
    SX, SY, SZ = occ.shape
    if 0 <= x0 < SX and 0 <= y0 < SY and 0 <= z0 < SZ and occ[x0, y0, z0]:
        return (x0, y0, z0)
    for r in range(1, radius + 1):
        best, bd = None, 1e9
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    x, y, z = x0 + dx, y0 + dy, z0 + dz
                    if 0 <= x < SX and 0 <= y < SY and 0 <= z < SZ and occ[x, y, z]:
                        d = dx * dx + dy * dy + dz * dz
                        if d < bd:
                            bd = d
                            best = (x, y, z)
        if best:
            return best
    return None


# ── Algorithms ───────────────────────────────────────────────────────

def run_astar(s, g, obs):
    """A* on the full-resolution (unit-cell) occupancy grid.

    NOTE: astar_3d._build_occupancy_grid always uses a 1-unit cell size, so a
    global ASTAR_SCALE downscale produces coarse paths that cut through the
    buildings once rescaled. Per-edge A* at full resolution is fast and keeps
    the detailed routes genuinely obstacle-free, so we plan at scale 1.
    """
    t0 = time.perf_counter()
    path = astar_3d.path_planning(
        bounds=BOUNDS, obstacles=obs,
        start=np.array(s, dtype=float), goal=np.array(g, dtype=float), seed=RRT_SEED)
    return path, time.perf_counter() - t0


def run_rrt(s, g, obs, max_iter=RRT_MAXITER, seed=RRT_SEED):
    np.random.seed(seed)
    p = rrt_module.RRTStar()
    p.bounds = np.array(BOUNDS, dtype=float)
    p.obstacles = obs
    p.start = np.array(s, dtype=float)
    p.goal = np.array(g, dtype=float)
    p.best_cost_to_goal = float('inf')
    p.step_size = RRT_STEP
    p.search_radius = 8.0
    p.max_iterations = max_iter
    p.goal_sample_rate = 0.3
    p.goal_threshold = RRT_GOALTHR
    p.informed_sampling = False
    t0 = time.perf_counter()
    path = p.path_planning()
    return path, time.perf_counter() - t0


# ── Post-validation and fix ───────────────────────────────────────────

def _is_free(pt, occ):
    x, y, z = int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))
    SX, SY, SZ = occ.shape
    if not (0 <= x < SX and 0 <= y < SY and 0 <= z < SZ):
        return False
    return bool(occ[x, y, z])


def _seg_free(p0, p1, occ):
    p0 = np.array(p0, dtype=float)
    p1 = np.array(p1, dtype=float)
    dist = np.linalg.norm(p1 - p0)
    if dist == 0:
        return _is_free(p0, occ)
    for t in np.linspace(0, 1, max(int(dist * 4) + 1, 5)):
        if not _is_free(p0 + t * (p1 - p0), occ):
            return False
    return True


def _snap_free(pt, occ, radius=8):
    x0, y0, z0 = int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))
    SX, SY, SZ = occ.shape
    if 0 <= x0 < SX and 0 <= y0 < SY and 0 <= z0 < SZ and occ[x0, y0, z0]:
        return [float(x0), float(y0), float(z0)]
    for r in range(1, radius + 1):
        best, bd = None, 1e9
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    x, y, z = x0 + dx, y0 + dy, z0 + dz
                    if 0 <= x < SX and 0 <= y < SY and 0 <= z < SZ and occ[x, y, z]:
                        d = dx * dx + dy * dy + dz * dz
                        if d < bd:
                            bd = d
                            best = [float(x), float(y), float(z)]
        if best:
            return best
    return list(pt)


def _find_bypass(p0, p1, occ, radius=10):
    cx = (p0[0] + p1[0]) / 2
    cy = (p0[1] + p1[1]) / 2
    cz = (p0[2] + p1[2]) / 2
    best, bd = None, 1e9
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dz in range(-3, 4):
                wp = [cx + dx, cy + dy, cz + dz]
                if _is_free(wp, occ) and _seg_free(p0, wp, occ) and _seg_free(wp, p1, occ):
                    d = (np.linalg.norm(np.array(wp) - np.array(p0)) +
                         np.linalg.norm(np.array(p1) - np.array(wp)))
                    if d < bd:
                        bd = d
                        best = wp
    return best


def _validate_and_fix_path(pts, occ):
    fixed = []
    for pt in pts:
        if not _is_free(pt, occ):
            pt = _snap_free(pt, occ)
        fixed.append(pt)

    result = [fixed[0]]
    for i in range(len(fixed) - 1):
        p0, p1 = fixed[i], fixed[i + 1]
        if not _seg_free(p0, p1, occ):
            bypass = _find_bypass(p0, p1, occ)
            if bypass:
                result.append([round(bypass[0], 1), round(bypass[1], 1), round(bypass[2], 1)])
        result.append(p1)
    return result


def _count_hits(pts, occ):
    """Obstacle hits remaining = number of polyline segments that still cross
    an obstacle, using the same collision test as _validate_and_fix_path."""
    hits = 0
    for i in range(len(pts) - 1):
        if not _seg_free(pts[i], pts[i + 1], occ):
            hits += 1
    return hits


def _path_len(pts):
    total = 0.0
    for i in range(len(pts) - 1):
        total += float(np.linalg.norm(np.array(pts[i + 1], dtype=float) -
                                      np.array(pts[i], dtype=float)))
    return total


# ── CSV parsing ──────────────────────────────────────────────────────

def parse_edge_map(s):
    """'S->RP_082:0 | RP_082->RP_079:1 | ...' -> ordered list of (edge_id, value_str)."""
    out = []
    if not s:
        return out
    for chunk in s.split('|'):
        chunk = chunk.strip()
        if not chunk:
            continue
        edge_id, _, val = chunk.rpartition(':')
        out.append((edge_id.strip(), val.strip()))
    return out


def to_bool(s):
    return str(s).strip().lower() in ('true', '1', 'yes')


def parse_run(row):
    """Turn one CSV row into a structured run: metadata + ordered edge list."""
    flags = parse_edge_map(row.get('route_edge_obstacle_hit_flag', ''))
    hits  = dict(parse_edge_map(row.get('route_edge_obstacle_hits', '')))
    times = dict(parse_edge_map(row.get('route_edge_times_s', '')))

    edges = []
    for order, (edge_id, flag_val) in enumerate(flags):
        frm, _, to = edge_id.partition('->')
        edges.append({
            'order':     order,
            'edge_id':   edge_id,
            'from':      frm.strip(),
            'to':        to.strip(),
            'flag':      to_bool(flag_val),
            'hits_before': int(float(hits.get(edge_id, 0) or 0)),
            'time_before': float(times.get(edge_id, 0) or 0),
        })

    def fnum(key, default=0.0):
        v = row.get(key, '')
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    return {
        'test_id':       str(row['experiment_id']).upper(),
        'path':          row.get('arrow_route', '').strip(),
        'flight_before': fnum('flight_time_s'),
        'hits_before':   int(fnum('obstacle_hit_points_count')),
        'cruise_speed':  fnum('cruise_speed_mps', CRUISE_SPEED) or CRUISE_SPEED,
        'edges':         edges,
    }


# ── Detailization ────────────────────────────────────────────────────

def detailize_edge(algo, edge, env, rp, obs, occ, speed):
    """Return a result dict for one edge under one algorithm."""
    fid, tid = edge['from'], edge['to']
    from_raw = node_coords(fid, env, rp)
    to_raw   = node_coords(tid, env, rp)

    base = {
        'order':       edge['order'],
        'edge_id':     edge['edge_id'],
        'from':        fid,
        'to':          tid,
        'time_before': round(edge['time_before'], 4),
        'hits_before': edge['hits_before'],
        'required':    edge['flag'],
    }

    # Edge with no obstacle hits -> skip, keep original 2 endpoints.
    if not edge['flag']:
        pts = [[round(from_raw[0], 1), round(from_raw[1], 1), round(from_raw[2], 1)],
               [round(to_raw[0], 1), round(to_raw[1], 1), round(to_raw[2], 1)]]
        base.update({
            'status':      'skipped_no_obstacle',
            'success':     True,
            'runtime_s':   0.0,
            'points':      pts,
            'points_after': 2,
            'time_after':  round(edge['time_before'], 4),   # unchanged
            'time_delta':  0.0,
            'hits_after':  0,
        })
        return base

    # Edge needs detailization.
    fi = snap(from_raw, occ)
    ti = snap(to_raw, occ)
    pts, success, seg_t = [], False, 0.0

    if fi and ti:
        try:
            if algo == 'astar':
                path, seg_t = run_astar(fi, ti, obs)
            else:
                path, seg_t = run_rrt(fi, ti, obs)
                if path is None:                       # one retry for RRT*
                    path, seg_t2 = run_rrt(fi, ti, obs, max_iter=RRT_MAXITER * 2, seed=7)
                    seg_t += seg_t2
            if path is not None and len(path) >= 2:
                raw = path.tolist()
                raw[0] = list(fi)
                raw[-1] = list(ti)
                pts = [[round(p[0], 1), round(p[1], 1), round(p[2], 1)] for p in raw]
                pts = _validate_and_fix_path(pts, occ)
                success = True
        except Exception as e:
            print(f"      ERROR {algo} {edge['edge_id']}: {e}")

    if success:
        hits_after = _count_hits(pts, occ)
        time_after = _path_len(pts) / speed
        status = 'detailized_obstacle_free' if hits_after == 0 else 'detailized_with_obstacle'
        base.update({
            'status':       status,
            'success':      True,
            'runtime_s':    round(seg_t, 4),
            'points':       pts,
            'points_after': len(pts),
            'time_after':   round(time_after, 4),
            'time_delta':   round(time_after - edge['time_before'], 4),
            'hits_after':   hits_after,
        })
    else:
        # Failed: keep original endpoints, report failure.
        pts = [[round(from_raw[0], 1), round(from_raw[1], 1), round(from_raw[2], 1)],
               [round(to_raw[0], 1), round(to_raw[1], 1), round(to_raw[2], 1)]]
        base.update({
            'status':       'failed',
            'success':      False,
            'runtime_s':    round(seg_t, 4),
            'points':       pts,
            'points_after': len(pts),
            'time_after':   round(edge['time_before'], 4),
            'time_delta':   0.0,
            'hits_after':   edge['hits_before'],
        })
    return base


def run_algorithm(run, algo_key, env, rp, obs, occ):
    speed = run['cruise_speed']
    segs = [detailize_edge(algo_key, e, env, rp, obs, occ, speed) for e in run['edges']]

    total_runtime = round(sum(s['runtime_s'] for s in segs), 4)
    points_after  = sum(s['points_after'] for s in segs)
    time_after    = round(sum(s['time_after'] for s in segs), 4)
    hits_after    = sum(s['hits_after'] for s in segs)
    required      = any(s['required'] for s in segs)
    # success: every edge that required detailization succeeded
    success = all(s['success'] for s in segs if s['required'])

    return {
        'segments':      segs,
        'total_runtime': total_runtime,
        'points_after':  points_after,
        'time_after':    time_after,
        'time_delta':    round(time_after - run['flight_before'], 4),
        'hits_after':    hits_after,
        'required':      required,
        'success':       success,
        'obstacle_free': hits_after == 0,
    }


# ── Excel output ─────────────────────────────────────────────────────

def xbool(b):
    return '=TRUE()' if b else '=FALSE()'


ROUTE_HEADER = [
    'test_id', 'algorithm', 'path',
    'input_flight_time_before_s', 'input_obstacle_hits_before_count',
    'input_hit_obstacle_before', 'input_detailization_required',
    'output_algorithm_runtime_s', 'output_detailization_success',
    'output_points_count_after', 'output_flight_time_after_s',
    'output_flight_time_delta_s', 'output_obstacle_hits_after_count',
    'output_hit_obstacle_after', 'output_obstacle_free_after',
]

SEG_HEADER = [
    'test_id', 'algorithm', 'edge_order', 'edge_id', 'from_node', 'to_node',
    'input_flight_time_before_s', 'input_obstacle_hits_before_count',
    'input_hit_obstacle_before', 'input_detailization_required',
    'output_algorithm_segment_runtime_s', 'output_segment_status',
    'output_detailization_success', 'output_points_count_after',
    'output_flight_time_after_s', 'output_flight_time_delta_s',
    'output_obstacle_hits_after_count', 'output_hit_obstacle_after',
    'output_obstacle_free_after',
]


def write_excel(route_rows, seg_rows):
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = 'rout_Summary'
    ws1.append(ROUTE_HEADER)
    for r in route_rows:
        ws1.append(r)

    ws2 = wb.create_sheet('Segment_Summary')
    ws2.append(SEG_HEADER)
    for r in seg_rows:
        ws2.append(r)

    wb.save(XLSX_PATH)


# ── Main ─────────────────────────────────────────────────────────────

def main():
    env, rp = load_maps()
    obs = build_obstacle_array(env)
    occ = build_occ(obs)
    grid = env.get('grid', {})
    print(f"Grid {grid}  cuboid obstacles: {len(obs)}  RP nodes: {len(rp)}")

    with open(CSV_PATH, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f, delimiter=';'))
    print(f"CSV rows: {len(rows)}  ->  {CSV_PATH}")

    route_rows, seg_rows = [], []

    for row in rows:
        run = parse_run(row)
        tid = run['test_id']
        n_req = sum(1 for e in run['edges'] if e['flag'])
        print(f"\n=== {tid}  edges={len(run['edges'])}  need_detail={n_req} ===")

        out_dir = os.path.join(OUT, tid, '3D')
        os.makedirs(out_dir, exist_ok=True)

        for algo_key, algo_label in ALGOS:
            res = run_algorithm(run, algo_key, env, rp, obs, occ)
            print(f"  {algo_label:12s} runtime={res['total_runtime']:.3f}s "
                  f"pts={res['points_after']} hits_after={res['hits_after']} "
                  f"success={res['success']}")

            # rout_Summary row
            route_rows.append([
                tid, algo_label, run['path'],
                round(run['flight_before'], 4), run['hits_before'],
                xbool(run['hits_before'] > 0), xbool(res['required']),
                res['total_runtime'], xbool(res['success']),
                res['points_after'], res['time_after'], res['time_delta'],
                res['hits_after'], xbool(res['hits_after'] > 0),
                xbool(res['obstacle_free']),
            ])

            # Segment_Summary rows
            for s in res['segments']:
                seg_rows.append([
                    tid, algo_label, s['order'], s['edge_id'], s['from'], s['to'],
                    s['time_before'], s['hits_before'],
                    xbool(s['hits_before'] > 0), xbool(s['required']),
                    s['runtime_s'], s['status'], xbool(s['success']),
                    s['points_after'], s['time_after'], s['time_delta'],
                    s['hits_after'], xbool(s['hits_after'] > 0),
                    xbool(s['hits_after'] == 0),
                ])

            # per-run JSON
            fname = 'detailed_route_3d_astar.json' if algo_key == 'astar' \
                    else 'detailed_route_3d_rrt.json'
            payload = {
                'algorithm':     algo_label,
                'test_id':       tid,
                'success':       res['success'],
                'free_obstacle': res['obstacle_free'],
                'runtime_s':     res['total_runtime'],
                'segments': [
                    {'from': s['from'], 'to': s['to'],
                     'status': s['status'], 'points': s['points']}
                    for s in res['segments']
                ],
            }
            with open(os.path.join(out_dir, fname), 'w') as f:
                json.dump(payload, f, indent=2)

    write_excel(route_rows, seg_rows)
    print(f"\nExcel  -> {XLSX_PATH}")
    print(f"JSON   -> {OUT}/<test_id>/3D/")
    print(f"Rows: rout_Summary={len(route_rows)}  Segment_Summary={len(seg_rows)}")


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    main()
