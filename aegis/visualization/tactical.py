"""Optional tactical map layers and recorded water discharge geometry."""
from panda3d.core import LineSegs, TextNode
import numpy as np


class TacticalLayers:
    def __init__(self, parent):
        self.parent = parent
        self.dynamic = None

    def update(self, snapshot, terrain, routes, sectors):
        if self.dynamic:
            self.dynamic.removeNode()
        root = self.parent.attachNewNode('operational overlays')
        self.dynamic = root
        n = terrain.n

        def point(r,c,offset=.18):
            return c,r,terrain.height(c,r)+offset

        def trace(name, points, color, thickness=2):
            if len(points)<2:
                return
            lines=LineSegs(name)
            lines.setThickness(thickness)
            lines.setColor(*color)
            lines.moveTo(*points[0])
            for position in points[1:]:
                lines.drawTo(*position)
            root.attachNewNode(lines.create()).setLightOff()

        if sectors:
            edges = np.linspace(0,n,4,dtype=int)
            for edge in edges[1:-1]-.5:
                trace('vertical sector', [point(r,edge) for r in range(n)], (.48,.82,.84,.9))
                trace('horizontal sector', [point(edge,c) for c in range(n)], (.48,.82,.84,.9))
            for r in range(3):
                for c in range(3):
                    y,x=(edges[r]+edges[r+1]-1)/2,(edges[c]+edges[c+1]-1)/2
                    text=TextNode('sector label');text.setText(f'S{r*3+c}');text.setTextColor(.68,.90,.91,1)
                    label=root.attachNewNode(text);label.setPos(*point(y,x,1.8));label.setScale(.60);label.setBillboardPointEye()

        colors = ((.50,.87,.92,1),(.54,.70,1,1),(.87,.71,.52,1))
        for i, unit in enumerate(snapshot['units']):
            r,c=unit['position']
            if routes:
                trace('unit route', [point(r,c),*[point(*p) for p in unit['path']]], colors[i])
                if unit['assignment'] is not None:
                    y,x=unit['assignment']
                    trace('assigned objective', [point(y,x,.3),point(y,x,1.7)], colors[i], 3)
            target=unit.get('discharge_target')
            if target and unit.get('discharge_tick')==snapshot['time']:
                y,x=target
                origin=np.array(point(r,c,.75)); end=np.array(point(y,x,.18))
                for spread in (-.10,0.,.10):
                    arc=[origin+(end-origin)*f+np.array([spread*f,0,1.7*f*(1-f)]) for f in np.linspace(0,1,8)]
                    trace('recorded water discharge', arc, (.37,.79,1,1), 2)
        if routes:
            for y,x in {tuple(p) for p in (snapshot.get('ai') or {}).get('targets',[])}:
                trace('reachable objective', [point(y-.19,x),point(y,x+.19),point(y+.19,x),point(y,x-.19),point(y-.19,x)],
                      (.55,.82,.78,1), 1)
