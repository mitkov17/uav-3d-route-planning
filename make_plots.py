"""
Generates comparison_3d_routes_vX.png — style matching curator's map.
Buildings as wireframe so routes are always visible.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import defaultdict
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE     = os.path.dirname(os.path.abspath(__file__))
BASE     = os.path.join(HERE, 'test')
MAPDIR   = os.path.join(BASE, 'map')
RESDIR   = os.path.join(HERE, 'results')
VERSIONS = ['v1', 'v3', 'v4', 'v5']

# ── Load ─────────────────────────────────────────────────────────────
with open(os.path.join(MAPDIR, 'dangerous_environment.json')) as f:
    env = json.load(f)
with open(os.path.join(MAPDIR, 'wifi_connection_map.json')) as f:
    wifi = json.load(f)

rp_dict  = {p['id']: p for p in wifi['wifi_points']}
clusters = wifi['wifi_clusters']

# ── Build buildings via BFS ───────────────────────────────────────────
xy_zs = defaultdict(list)
for row in env['rows']:
    if row[4] == 1:
        xy_zs[(row[0], row[1])].append(row[2])

visited_xy = set()
buildings  = []

def bfs(sx, sy):
    queue, cells = [(sx, sy)], []
    while queue:
        cx, cy = queue.pop()
        if (cx,cy) in visited_xy or (cx,cy) not in xy_zs: continue
        visited_xy.add((cx,cy)); cells.append((cx,cy))
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            nb=(cx+dx,cy+dy)
            if nb not in visited_xy and nb in xy_zs: queue.append(nb)
    return cells

for xy in list(xy_zs):
    if xy not in visited_xy:
        cells = bfs(*xy)
        if cells:
            xs=[c[0] for c in cells]; ys=[c[1] for c in cells]
            zh = max(z for c in cells for z in xy_zs[c]) + 1
            buildings.append((min(xs),min(ys),max(xs)+1,max(ys)+1,zh))

# ── Draw building as wireframe + ghost fill ───────────────────────────
def draw_box(ax, x0,y0,x1,y1,zh, wire_color=(0.45,0.45,0.45,0.5)):
    # Ghost fill (very transparent)
    verts = [
        [(x0,y0,0),(x1,y0,0),(x1,y1,0),(x0,y1,0)],
        [(x0,y0,zh),(x1,y0,zh),(x1,y1,zh),(x0,y1,zh)],
        [(x0,y0,0),(x1,y0,0),(x1,y0,zh),(x0,y0,zh)],
        [(x0,y1,0),(x1,y1,0),(x1,y1,zh),(x0,y1,zh)],
        [(x0,y0,0),(x0,y1,0),(x0,y1,zh),(x0,y0,zh)],
        [(x1,y0,0),(x1,y1,0),(x1,y1,zh),(x1,y0,zh)],
    ]
    poly = Poly3DCollection(verts, alpha=0.06, linewidth=0)
    poly.set_facecolor('#999999')
    poly.set_edgecolor('none')
    ax.add_collection3d(poly)
    # Wireframe edges
    for e in [
        [(x0,y0,0),(x1,y0,0)],[(x1,y0,0),(x1,y1,0)],
        [(x1,y1,0),(x0,y1,0)],[(x0,y1,0),(x0,y0,0)],
        [(x0,y0,zh),(x1,y0,zh)],[(x1,y0,zh),(x1,y1,zh)],
        [(x1,y1,zh),(x0,y1,zh)],[(x0,y1,zh),(x0,y0,zh)],
        [(x0,y0,0),(x0,y0,zh)],[(x1,y0,0),(x1,y0,zh)],
        [(x1,y1,0),(x1,y1,zh)],[(x0,y1,0),(x0,y1,zh)],
    ]:
        ax.plot([e[0][0],e[1][0]],[e[0][1],e[1][1]],[e[0][2],e[1][2]],
                color=wire_color, lw=0.6)

# ── Helpers ───────────────────────────────────────────────────────────
def node_coords(nid):
    if nid=='S': s=env['start']; return (float(s['x']),float(s['y']),float(s['z']))
    if nid=='G': g=env['goal'];  return (float(g['x']),float(g['y']),float(g['z']))
    p=rp_dict[nid]; return (float(p['x']),float(p['y']),float(p['z']))

# ── Main plot ─────────────────────────────────────────────────────────
def make_plot(version):
    with open(os.path.join(BASE, version,'route_sampled_points.json')) as f:
        route_data = json.load(f)
    with open(os.path.join(RESDIR,version,'3D','detailed_route_3d_astar.json')) as f:
        r_astar = json.load(f)
    with open(os.path.join(RESDIR,version,'3D','detailed_route_3d_rrt.json')) as f:
        r_rrt = json.load(f)

    fig = plt.figure(figsize=(16,11))
    ax  = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('#f5f5f5')
    fig.patch.set_facecolor('white')

    # ── Buildings (wireframe, drawn first so routes appear on top) ──
    for (x0,y0,x1,y1,zh) in buildings:
        wc = (0.40,0.40,0.40,0.45) if zh<=13 else (0.30,0.30,0.30,0.55)
        draw_box(ax, x0,y0,x1,y1,zh, wire_color=wc)

    # ── RC cluster polygons ──
    rc_colors=['#00bb44','#00aa33','#009933','#00cc44','#00bb55']
    perimeter_ids=set(); interior_ids=set()
    for i,cluster in enumerate(clusters):
        perimeter_ids.update(cluster['perimeter_point_ids'])
        interior_ids.update(cluster['interior_point_ids'])
        poly=cluster['polygon']
        xs=[p['x'] for p in poly]; ys=[p['y'] for p in poly]
        # Ground fill
        gv=[[(p['x'],p['y'],0) for p in poly]]
        gc=Poly3DCollection(gv, alpha=0.15)
        gc.set_facecolor(rc_colors[i%len(rc_colors)])
        gc.set_edgecolor(rc_colors[i%len(rc_colors)])
        gc.set_linewidth(2.0)
        ax.add_collection3d(gc)
        cx=sum(xs)/len(xs); cy=sum(ys)/len(ys)
        ax.text(cx,cy,0.4,cluster['id'],fontsize=6.5,
                color='#005522',fontweight='bold',ha='center')

    # ── All RP points ──
    for rp in rp_dict.values():
        x,y,z=rp['x'],rp['y'],rp['z']
        rid=rp['id']
        if rid in interior_ids:      c,sz='#2255dd',22
        elif rid in perimeter_ids:   c,sz='#cc55cc',18
        else:                        c,sz='#cc2222',20
        ax.scatter(x,y,z,c=c,s=sz,depthshade=False,alpha=0.8)
        ax.text(x,y,z+0.5,rid.replace('RP_',''),fontsize=3.8,
                color='#222244',ha='center',va='bottom',alpha=0.75)

    # ── High-level route ──
    nodes=route_data['path_node_ids']
    coords=[node_coords(n) for n in nodes]
    ax.plot([c[0] for c in coords],[c[1] for c in coords],[c[2] for c in coords],
            color='#333333',ls='--',lw=1.0,alpha=0.35)

    # ── Route nodes S/G/RP ──
    for nid,(x,y,z) in zip(nodes,coords):
        if nid=='S':
            ax.scatter(x,y,z,c='#00ee00',s=160,marker='*',depthshade=False,zorder=10)
            ax.text(x-1,y,z+1.3,f'S\n({x:.0f},{y:.0f},{z:.0f})',
                    fontsize=7.5,color='#004400',fontweight='bold',ha='right')
        elif nid=='G':
            ax.scatter(x,y,z,c='#ee0000',s=160,marker='*',depthshade=False,zorder=10)
            ax.text(x+1,y,z+1.3,f'G\n({x:.0f},{y:.0f},{z:.0f})',
                    fontsize=7.5,color='#880000',fontweight='bold')
        else:
            ax.scatter(x,y,z,c='#1144bb',s=45,depthshade=False,zorder=9)
            ax.text(x,y,z+1.0,nid,fontsize=5.5,color='#001188',
                    ha='center',fontweight='bold')

    # ── Detailed routes (drawn last = on top) ──
    route_styles=[
        (r_astar,'#1a5cd6','-', 2.5,'3D A*'),
        (r_rrt,  '#e07800','--',2.0,'RRT*'),
    ]
    for result,color,ls,lw,algoname in route_styles:
        pts=[]
        for seg in result['segments']:
            if seg['success'] and seg['points']: pts.extend(seg['points'])
        if pts:
            ax.plot([p[0] for p in pts],[p[1] for p in pts],[p[2] for p in pts],
                    color=color,lw=lw,ls=ls,alpha=0.97,zorder=20)

    # ── Legend ──
    n_a=sum(1 for s in r_astar['segments'] if s['success'])
    n_r=sum(1 for s in r_rrt['segments']   if s['success'])
    ta=r_astar['runtime_s']['total_route']; tr=r_rrt['runtime_s']['total_route']
    leg=[
        Patch(facecolor='#aaaaaa',edgecolor='#555555',alpha=0.5,label='3D building / obstacle'),
        Patch(facecolor='#00cc55',edgecolor='#00aa44',alpha=0.4,label='Reconnection cluster (RC)'),
        Line2D([0],[0],marker='o',color='w',markerfacecolor='#2255dd',markersize=7,label='Interior cluster point, z=15 m'),
        Line2D([0],[0],marker='o',color='w',markerfacecolor='#cc55cc',markersize=7,label='Perimeter cluster point, z=10 m'),
        Line2D([0],[0],marker='o',color='w',markerfacecolor='#cc2222',markersize=7,label='Standalone outside-cluster point, z=10 m'),
        Line2D([0],[0],marker='*',color='w',markerfacecolor='#00ee00',markersize=12,label='Start S'),
        Line2D([0],[0],marker='*',color='w',markerfacecolor='#ee0000',markersize=12,label='Goal G'),
        Line2D([0],[0],ls='--',color='#333333',lw=1.2,alpha=0.5,label='High-level route'),
        Line2D([0],[0],ls='-', color='#1a5cd6',lw=2.2,label=f'3D A*  {ta:.2f}s  {n_a}/{len(r_astar["segments"])} segs'),
        Line2D([0],[0],ls='--',color='#e07800',lw=2.0,label=f'RRT*  {tr:.2f}s  {n_r}/{len(r_rrt["segments"])} segs'),
    ]
    ax.legend(handles=leg,loc='upper left',fontsize=7.5,
              framealpha=0.92,edgecolor='#cccccc',borderpad=0.8)

    ax.set_xlim(0,100); ax.set_ylim(0,100); ax.set_zlim(0,20)
    ax.set_xlabel('X',fontsize=9,labelpad=6)
    ax.set_ylabel('Y',fontsize=9,labelpad=6)
    ax.set_zlabel('Z',fontsize=9,labelpad=4)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=30,azim=-60)

    fig.suptitle(f'{version.upper()} — 3D Detailed Routes\n{route_data["arrow_route"]}',
                 fontsize=10,y=0.98)
    plt.tight_layout(rect=[0,0,1,0.96])
    out=os.path.join(RESDIR,version,f'comparison_3d_routes_{version}.png')
    plt.savefig(out,dpi=150,bbox_inches='tight',facecolor='white')
    plt.close()
    print(f'  Saved: {out}')

for v in VERSIONS:
    print(f'Plotting {v.upper()}...')
    make_plot(v)
print('Done.')
