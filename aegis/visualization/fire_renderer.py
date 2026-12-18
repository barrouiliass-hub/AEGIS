import math
import numpy as np
from panda3d.core import TransparencyAttrib
from .geometry import Mesh


class Effects:
    def __init__(self,parent,quality):
        self.pool=[]
        for index in range(quality['effects']):
            root=parent.attachNewNode('fire effect')
            m=Mesh()
            m.cone(0,0,0,.42,1.3,(1,.26,.035,.9),5)
            m.cone(0,0,0,.24,.8,(1,.82,.2,1),5)
            m.cone(.27,.02,0,.22,1.02,(1,.46,.075,.88),5)
            m.cone(-.20,-.06,0,.20,.86,(.98,.28,.042,.8),5)
            flame=root.attachNewNode(m.node('flame'))
            smoke=None
            if quality['smoke'] and index < (quality['effects']//2):
                s=Mesh()
                center=(0,0,0); middle=(.48,.49,.46,.36); outer=(.48,.49,.46,0)
                for i in range(12):
                    a,b=(j*math.tau/12 for j in (i,i+1))
                    s.shaded_triangle(center,(math.cos(a),0,math.sin(a)),(math.cos(b),0,math.sin(b)),(middle,outer,outer))
                smoke=root.attachNewNode(s.node('smoke'))
                smoke.setBillboardPointEye()
                smoke.setDepthWrite(False)
            root.setTransparency(TransparencyAttrib.MAlpha)
            root.setTwoSided(True)
            root.hide()
            self.pool.append((root,flame,smoke))
        self.positions=[]

    def update(self,snapshot,landscape):
        burning=np.argwhere(np.asarray(snapshot['arrays']['status'])==1)[:len(self.pool)]
        self.positions=[(float(c),float(r),landscape.height(c,r)) for r,c in burning]
        for i,(root,_,_) in enumerate(self.pool):
            if i < len(self.positions):
                root.show()
                root.setPos(*self.positions[i])
            else:
                root.hide()

    def animate(self,t,wind):
        angle=math.radians(wind['direction'])
        for i,(root,flame,smoke) in enumerate(self.pool[:len(self.positions)]):
            flame.setScale(1,1,.85+.25*math.sin(t*8+i*2))
            if smoke:
                phase=(t*.35+i*.19)%1
                drift=phase*(1.2+.17*wind['speed'])
                smoke.setPos(math.cos(angle)*drift,math.sin(angle)*drift,1.05+phase*3.1)
                smoke.setScale(.43+phase*.95)
                smoke.setColorScale(1,1,1,.95*(1-phase))
