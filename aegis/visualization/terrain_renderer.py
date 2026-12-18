import numpy as np
from .geometry import Mesh
from aegis.simulation.state import Terrain, Cell


class Landscape:
    def __init__(self, parent, snapshot, quality):
        self.root = parent.attachNewNode('landscape')
        arrays = snapshot['arrays']
        self.elevation = np.asarray(arrays['elevation'])
        self.terrain = np.asarray(arrays['terrain'])
        self.density = np.asarray(arrays['density'])
        self.n = len(self.elevation)
        self.quality = quality
        self.chunks, self.previous = {}, None
        self.seed = snapshot['seed']
        self.build_ground()
        self.update(snapshot)

    def height(self, x, y):
        # The same piecewise triangular surface used by the terrain mesh.
        upper = self.n - 1.001
        x, y = max(0., min(float(x),upper)), max(0., min(float(y),upper))
        c, r = int(x), int(y)
        dx, dy = x-c, y-r
        a, b = self.elevation[r,c], self.elevation[r,c+1]
        c0, d = self.elevation[r+1,c+1], self.elevation[r+1,c]
        return float(a+dx*(b-a)+dy*(c0-b) if dx >= dy else a+dx*(c0-d)+dy*(d-a))

    def build_ground(self):
        mesh = Mesh()
        slope_row, slope_col = np.gradient(self.elevation)
        grade = np.clip(np.hypot(slope_row, slope_col) * 1.4, 0, 1)
        rows, cols = np.indices(self.elevation.shape)
        grain = .035 * np.sin(rows*.87 + cols*.7) + .025 * np.cos(cols*1.76-rows*.61)
        ochre = np.clip(.4*grade + .5*self.elevation/8 - .25*self.density + grain, 0, 1)
        grass = np.array([.17,.30,.20]); rock = np.array([.49,.43,.34])
        palette = grass + ochre[...,None] * (rock-grass) + grain[...,None]
        for r in range(self.n-1):
            for c in range(self.n-1):
                pts = [(c,r,self.elevation[r,c]),(c+1,r,self.elevation[r,c+1]),
                       (c+1,r+1,self.elevation[r+1,c+1]),(c,r+1,self.elevation[r+1,c])]
                a,b,d,e = [tuple(palette[y,x])+(1,) for y,x in ((r,c),(r,c+1),(r+1,c+1),(r+1,c))]
                mesh.shaded_triangle(*pts[:3],(a,b,d))
                mesh.shaded_triangle(pts[0],pts[2],pts[3],(a,d,e))
        ground = self.root.attachNewNode(mesh.node('mountain terrain'))
        ground.setTwoSided(True)
        detail = Mesh()
        for r in range(self.n):
            for c in range(self.n):
                kind = self.terrain[r,c]
                if kind not in (Terrain.WATER,Terrain.ROAD):
                    continue
                color = (.095,.38,.46,1) if kind == Terrain.WATER else (.50,.44,.34,1)
                for ry in (-.5,0.):
                    for cx in (-.5,0.):
                        points = [(c+cx+dx,r+ry+dy,self.height(c+cx+dx,r+ry+dy)+.05)
                                  for dx,dy in ((0,0),(.5,0),(.5,.5),(0,.5))]
                        ripple = .025*np.sin(r*1.7+c*.36+ry*1.9) if kind==Terrain.WATER else .015*np.cos(r+c)
                        detail.quad(*points,tuple(v+ripple for v in color[:3])+(1,))
        self.root.attachNewNode(detail.node('water and access roads')).setTwoSided(True)
        base = Mesh()
        base.box((self.n-1)/2,(self.n-1)/2,-3.25,self.n+1,self.n+1,.56,(.10,.15,.17,1))
        # Exposed soil cross-section connects the rendered surface to the survey base.
        edges = [(i,0) for i in range(self.n)] + [(self.n-1,i) for i in range(1,self.n)]
        edges += [(i,self.n-1) for i in range(self.n-2,-1,-1)] + [(0,i) for i in range(self.n-2,-1,-1)]
        for (x,y),(xx,yy) in zip(edges,edges[1:]):
            high = [(x,y,self.elevation[y,x]),(xx,yy,self.elevation[yy,xx])]
            base.quad((x,y,-1.3),(xx,yy,-1.3),high[1],high[0],(.25,.22,.164,1))
            base.quad((x,y,-2.7),(xx,yy,-2.7),(xx,yy,-1.3),(x,y,-1.3),(.16,.17,.15,1))
        self.root.attachNewNode(base.node('diorama foundation'))

    def update(self, snapshot):
        status = np.asarray(snapshot['arrays']['status'])
        history = np.asarray(snapshot['arrays']['burn_history'])
        for r0 in range(0,self.n,5):
            for c0 in range(0,self.n,5):
                sl = np.s_[r0:r0+5,c0:c0+5]
                if self.previous is not None and np.array_equal(status[sl],self.previous[sl]):
                    continue
                key = r0,c0
                if key in self.chunks:
                    self.chunks[key].removeNode()
                mesh = Mesh()
                rng = np.random.default_rng(self.seed + r0*1000+c0+80000)
                for r in range(r0,min(self.n,r0+5)):
                    for c in range(c0,min(self.n,c0+5)):
                        if self.terrain[r,c] != Terrain.FOREST:
                            continue
                        damaged = bool(history[r,c])
                        for _ in range(self.quality['trees_per_cell']):
                            dx,dy = rng.uniform(-.43,.43,2)
                            h, shape, variance = rng.uniform(.68,2.35), rng.random(), rng.random()
                            shade = rng.uniform(0,.11)
                            if variance > self.density[r,c]:
                                continue
                            x,y = c+dx,r+dy
                            z = self.height(x,y)
                            col = (.14,.12,.104,1) if damaged else (.07+shade*.55,.22+shade,.14+shade*.35,1)
                            mesh.cone(x,y,z,.075,h*.65,(.25,.18,.11,1),5)
                            if status[r,c] != Cell.BURNED:
                                if shape < .23:
                                    mesh.cone(x,y,z+h*.20,h*.31,h*.62,col,7)
                                    mesh.cone(x+h*.12,y,z+h*.41,h*.23,h*.49,col,6)
                                else:
                                    mesh.cone(x,y,z+.19,h*.18,h*.76,col,6)
                                    mesh.cone(x,y,z+h*.47,h*.145,h*.66,col,5)
                                    if shape > .78 and self.quality['trees_per_cell'] > 1:
                                        mesh.cone(x,y,z+h*.78,h*.10,h*.48,col,5)
                        if damaged or status[r,c]==Cell.SUPPRESSED:
                            pts=[(c+dx,r+dy,self.height(c+dx,r+dy)+.055) for dx,dy in ((-.48,-.48),(.48,-.48),(.48,.48),(-.48,.48))]
                            color = (.12,.30,.31,1) if status[r,c]==Cell.SUPPRESSED else (.16,.12,.095,1)
                            mesh.quad(*pts,color)
                node=self.root.attachNewNode(mesh.node(f'forest {key}'))
                node.setTwoSided(True)
                self.chunks[key]=node
        self.previous=status.copy()
