"""
UAV 3D Route Detailing Experiment — V1, V3, V4, V5
Algorithms: 3D A*, RRT*
"""

import json, time, os, sys, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import astar_3d
import rrt_star as rrt_module

warnings.filterwarnings('ignore')

if len(sys.argv) > 1:
    BASE = sys.argv[1]
else:
    BASE = os.path.join(HERE, 'test')

MAPDIR   = os.path.join(BASE, 'map')
OUT      = os.path.join(HERE, 'results')
VERSIONS = ['v1', 'v3', 'v4', 'v5']
BOUNDS   = [[0, 100], [0, 100], [0, 20]]


# ── Environment ──────────────────────────────────────────────────────

def load_maps():
    with open(os.path.join(MAPDIR, 'dangerous_environment.json')) as f:
        env = json.load(f)
    with open(os.path.join(MAPDIR, 'wifi_connection_map.json')) as f:
        wifi = json.load(f)
    rp_dict = {p['id']: p for p in wifi['wifi_points']}
    return env, rp_dict


def build_obstacle_array(env):
    col_max, col_min = {}, {}
    for row in env['rows']:
        x, y, z = row[0], row[1], row[2]
        if row[4] == 1:
            if (x, y) not in col_min:
                col_min[(x, y)] = z;  col_max[(x, y)] = z
            else:
                col_min[(x, y)] = min(col_min[(x, y)], z)
                col_max[(x, y)] = max(col_max[(x, y)], z)
    return np.array([[x, y, col_min[(x,y)], x+1, y+1, col_max[(x,y)]+1]
                     for (x, y) in col_max], dtype=float)


def build_occ(obstacles_arr):
    return astar_3d._build_occupancy_grid(np.array(BOUNDS, dtype=float), obstacles_arr)


def snap(xyz, occ, radius=8):
    x0, y0, z0 = int(round(xyz[0])), int(round(xyz[1])), int(round(xyz[2]))
    SX, SY, SZ = occ.shape
    if 0<=x0<SX and 0<=y0<SY and 0<=z0<SZ and occ[x0,y0,z0]:
        return (x0, y0, z0)
    for r in range(1, radius+1):
        best, bd = None, 1e9
        for dx in range(-r, r+1):
            for dy in range(-r, r+1):
                for dz in range(-r, r+1):
                    x,y,z=x0+dx,y0+dy,z0+dz
                    if 0<=x<SX and 0<=y<SY and 0<=z<SZ and occ[x,y,z]:
                        d=dx*dx+dy*dy+dz*dz
                        if d<bd: bd=d; best=(x,y,z)
        if best: return best
    return None


def node_coords(nid, env, rp):
    if nid=='S':  s=env['start']; return (float(s['x']),float(s['y']),float(s['z']))
    if nid=='G':  g=env['goal'];  return (float(g['x']),float(g['y']),float(g['z']))
    p=rp[nid]; return (float(p['x']),float(p['y']),float(p['z']))


# ── Algorithms ───────────────────────────────────────────────────────

def run_astar(s, g, obs):
    t0 = time.perf_counter()
    path = astar_3d.path_planning(
        bounds=BOUNDS, obstacles=obs,
        start=np.array(s,dtype=float), goal=np.array(g,dtype=float), seed=42)
    return path, time.perf_counter()-t0


def run_rrt(s, g, obs, max_iter=2500, seed=42):
    np.random.seed(seed)
    p = rrt_module.RRTStar()
    p.bounds=np.array(BOUNDS,dtype=float); p.obstacles=obs
    p.start=np.array(s,dtype=float); p.goal=np.array(g,dtype=float)
    p.best_cost_to_goal=float('inf')
    p.step_size=1.5; p.search_radius=8.0
    p.max_iterations=max_iter
    p.goal_sample_rate=0.3; p.goal_threshold=3.0
    p.informed_sampling=False
    t0 = time.perf_counter()
    path = p.path_planning()
    return path, time.perf_counter()-t0


# ── Post-validation and fix ───────────────────────────────────────────

def _is_free(pt, occ):
    x,y,z = int(round(pt[0])), int(round(pt[1])), int(round(pt[2]))
    SX,SY,SZ = occ.shape
    if not (0<=x<SX and 0<=y<SY and 0<=z<SZ): return False
    return bool(occ[x,y,z])

def _seg_free(p0, p1, occ):
    p0=np.array(p0,dtype=float); p1=np.array(p1,dtype=float)
    dist=np.linalg.norm(p1-p0)
    if dist==0: return True
    for t in np.linspace(0,1,max(int(dist*4)+1,5)):
        p=p0+t*(p1-p0)
        if not _is_free(p, occ): return False
    return True

def _snap_free(pt, occ, radius=8):
    x0,y0,z0=int(round(pt[0])),int(round(pt[1])),int(round(pt[2]))
    SX,SY,SZ=occ.shape
    if 0<=x0<SX and 0<=y0<SY and 0<=z0<SZ and occ[x0,y0,z0]:
        return [float(x0),float(y0),float(z0)]
    for r in range(1,radius+1):
        best,bd=None,1e9
        for dx in range(-r,r+1):
            for dy in range(-r,r+1):
                for dz in range(-r,r+1):
                    x,y,z=x0+dx,y0+dy,z0+dz
                    if 0<=x<SX and 0<=y<SY and 0<=z<SZ and occ[x,y,z]:
                        d=dx*dx+dy*dy+dz*dz
                        if d<bd: bd=d; best=[float(x),float(y),float(z)]
        if best: return best
    return pt

def _find_bypass(p0, p1, occ, radius=10):
    """Find a bypass waypoint when segment p0->p1 is blocked."""
    cx = (p0[0]+p1[0])/2; cy = (p0[1]+p1[1])/2; cz = (p0[2]+p1[2])/2
    best, bd = None, 1e9
    for dx in range(-radius,radius+1):
        for dy in range(-radius,radius+1):
            for dz in range(-3,4):
                wp = [cx+dx, cy+dy, cz+dz]
                if _is_free(wp, occ) and _seg_free(p0,wp,occ) and _seg_free(wp,p1,occ):
                    d = (np.linalg.norm(np.array(wp)-np.array(p0)) +
                         np.linalg.norm(np.array(p1)-np.array(wp)))
                    if d < bd: bd=d; best=wp
    return best

def _validate_and_fix_path(pts, occ):
    """
    1. Snap any blocked waypoints to nearest free cell.
    2. Insert bypass waypoints for any segment that crosses an obstacle.
    Returns fixed path.
    """
    # Step 1: snap blocked points
    fixed = []
    for pt in pts:
        if not _is_free(pt, occ):
            pt = _snap_free(pt, occ)
        fixed.append(pt)

    # Step 2: fix blocked segments
    result = [fixed[0]]
    for i in range(len(fixed)-1):
        p0=fixed[i]; p1=fixed[i+1]
        if not _seg_free(p0, p1, occ):
            bypass = _find_bypass(p0, p1, occ)
            if bypass:
                result.append([round(bypass[0],1),round(bypass[1],1),round(bypass[2],1)])
        result.append(p1)
    return result

# ── Route builder ────────────────────────────────────────────────────

def build_route(version, algo, route_data, env, rp, obs, occ):
    label = '3D_A_star' if algo=='astar' else '3D_RRT_star'
    segs_out = []
    t_start = time.perf_counter()

    for order, seg in enumerate(route_data['segments']):
        fid, tid = seg['from'], seg['to']
        from_raw = node_coords(fid, env, rp)
        to_raw   = node_coords(tid, env, rp)
        fi = snap(from_raw, occ)
        ti = snap(to_raw, occ)

        print(f"    [{algo}] {fid}{fi} -> {tid}{ti}", end='  ')

        pts, success, seg_t = [], False, None
        if fi and ti:
            try:
                if algo=='astar':
                    path, seg_t = run_astar(fi, ti, obs)
                else:
                    path, seg_t = run_rrt(fi, ti, obs)
                    # retry with more iterations if failed
                    if path is None:
                        print(f"(retry)", end='  ')
                        path, seg_t2 = run_rrt(fi, ti, obs, max_iter=5000, seed=7)
                        seg_t = (seg_t or 0) + seg_t2

                if path is not None and len(path)>=2:
                    raw = path.tolist()
                    raw[0]=list(fi); raw[-1]=list(ti)
                    pts=[[round(p[0],1),round(p[1],1),round(p[2],1)] for p in raw]
                    pts=_validate_and_fix_path(pts, occ)
                    success=True
            except Exception as e:
                print(f"ERROR:{e}", end='  ')

        status='OK' if success else 'FAIL'
        t_str=f"{seg_t:.3f}s" if seg_t else "?s"
        print(f"-> {status} {t_str} {len(pts)}pts")

        segs_out.append({
            "order":    order, "from": fid, "to": tid,
            "success":  success,
            "runtime_s": round(seg_t,4) if seg_t else None,
            "points":   pts
        })

    total_t = time.perf_counter()-t_start
    per_seg = {f"{s['from']}->{s['to']}": s['runtime_s'] for s in segs_out}

    return {
        "test_id":      version.upper(),
        "algorithm":    label,
        "source_route": "route_sampled_points.json",
        "success":      all(s['success'] for s in segs_out),
        "runtime_s": {
            "total_route": round(total_t,4),
            "per_segment": per_seg,
            "description": "Total and per-segment wall-clock runtime (seconds)."
        },
        "segments": segs_out
    }


# ── Plot ─────────────────────────────────────────────────────────────

def make_plot(version, env, rp, route_data, r_astar, r_rrt, out_png):
    fig = plt.figure(figsize=(14,9))
    ax = fig.add_subplot(111, projection='3d')

    cols = defaultdict(list)
    for row in env['rows']:
        if row[4]==1: cols[(row[0],row[1])].append(row[2])
    for i,((x,y),zs) in enumerate(cols.items()):
        if i%4==0:
            z0,z1=min(zs),max(zs)+1
            ax.bar3d(x,y,z0,1,1,z1-z0,color='#aaaaaa',alpha=0.18,edgecolor='none')

    nodes = route_data['path_node_ids']
    coords = [node_coords(n,env,rp) for n in nodes]
    hx=[c[0] for c in coords]; hy=[c[1] for c in coords]; hz=[c[2] for c in coords]
    ax.plot(hx,hy,hz,'k--',lw=1.2,alpha=0.35,label='High-level route')

    for nid,(x,y,z) in zip(nodes,coords):
        if nid=='S':
            ax.scatter(x,y,z,c='lime',s=100,marker='^',zorder=6)
            ax.text(x,y,z+1,'S',fontsize=7,color='green',fontweight='bold')
        elif nid=='G':
            ax.scatter(x,y,z,c='red',s=100,marker='v',zorder=6)
            ax.text(x,y,z+1,'G',fontsize=7,color='red',fontweight='bold')
        else:
            ax.scatter(x,y,z,c='steelblue',s=30,zorder=5)
            ax.text(x,y,z+0.7,nid,fontsize=5,color='navy')

    for key,color,ls,result in [('astar','royalblue','-',r_astar),
                                 ('rrt','darkorange','--',r_rrt)]:
        if result is None: continue
        pts=[]
        for seg in result['segments']:
            if seg['success'] and seg['points']: pts.extend(seg['points'])
        if pts:
            n_ok = sum(1 for s in result['segments'] if s['success'])
            t_tot = result['runtime_s']['total_route']
            lbl = f"{'3D A*' if key=='astar' else 'RRT*'}  {t_tot:.2f}s  {n_ok}/{len(result['segments'])} segs"
            ax.plot([p[0] for p in pts],[p[1] for p in pts],[p[2] for p in pts],
                    color=color,lw=2,ls=ls,alpha=0.9,label=lbl)

    ax.set_xlim(0,100); ax.set_ylim(0,100); ax.set_zlim(0,20)
    ax.set_xlabel('X',fontsize=8); ax.set_ylabel('Y',fontsize=8); ax.set_zlabel('Z',fontsize=8)
    ax.set_title(f"{version.upper()} — 3D Detailed Routes\n{route_data['arrow_route']}",fontsize=9)
    ax.legend(fontsize=7,loc='upper left')
    ax.view_init(elev=28,azim=-50)
    plt.tight_layout()
    plt.savefig(out_png,dpi=130,bbox_inches='tight')
    plt.close()
    print(f"    Saved: {out_png}")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    env, rp = load_maps()
    obs = build_obstacle_array(env)
    occ = build_occ(obs)
    print(f"Grid: {env['grid']}  cuboid obstacles: {len(obs)}")

    for version in VERSIONS:
        print(f"\n{'='*60}\n  {version.upper()}")
        with open(os.path.join(BASE, version, 'route_sampled_points.json')) as f:
            route_data = json.load(f)
        print(f"  Route: {route_data['arrow_route']}")

        out_dir = os.path.join(OUT, version, '3D')
        os.makedirs(out_dir, exist_ok=True)

        print(f"\n  A*:")
        r_astar = build_route(version,'astar',route_data,env,rp,obs,occ)
        with open(os.path.join(out_dir,'detailed_route_3d_astar.json'),'w') as f:
            json.dump(r_astar,f,indent=2)

        print(f"\n  RRT*:")
        r_rrt = build_route(version,'rrt',route_data,env,rp,obs,occ)
        with open(os.path.join(out_dir,'detailed_route_3d_rrt.json'),'w') as f:
            json.dump(r_rrt,f,indent=2)

        print(f"\n  Plot:")
        make_plot(version,env,rp,route_data,r_astar,r_rrt,
                  os.path.join(OUT,version,f'comparison_3d_routes_{version}.png'))

        print(f"  A*  success={r_astar['success']}  total={r_astar['runtime_s']['total_route']}s")
        print(f"  RRT* success={r_rrt['success']}  total={r_rrt['runtime_s']['total_route']}s")

    print(f"\nAll done → {OUT}")

if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    main()
