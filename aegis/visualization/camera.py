import math
from panda3d.core import Point3


class OrbitCamera:
    def __init__(self,app,size):
        self.app,self.size=app,size
        self.last=None
        self.reset()

    def reset(self):
        self.target=Point3((self.size-1)/2,(self.size-1)/2,1.5)
        self.yaw,self.pitch,self.distance=-40,48,self.size*1.70
        self.apply()

    def apply(self):
        y,p=math.radians(self.yaw),math.radians(self.pitch)
        self.app.camera.setPos(self.target+Point3(self.distance*math.cos(p)*math.sin(y),
                                                -self.distance*math.cos(p)*math.cos(y),self.distance*math.sin(p)))
        self.app.camera.lookAt(self.target)

    def zoom(self,factor):
        self.distance=max(8,min(self.size*2.2,self.distance*factor))
        self.apply()

    def update(self):
        mw=self.app.mouseWatcherNode
        if mw is None or not mw.hasMouse():
            self.last=None
            return
        p=mw.getMouse()
        xy=p.x,p.y
        if self.last:
            dx,dy=xy[0]-self.last[0],xy[1]-self.last[1]
            if self.app.drag=='orbit':
                self.yaw-=dx*140
                self.pitch=max(18,min(88,self.pitch+dy*100))
            elif self.app.drag=='pan':
                a=math.radians(self.yaw)
                self.target.x+=(-dx*math.cos(a)+dy*math.sin(a))*self.distance*.5
                self.target.y+=(-dx*math.sin(a)-dy*math.cos(a))*self.distance*.5
                self.target.x=max(0,min(self.size-1,self.target.x))
                self.target.y=max(0,min(self.size-1,self.target.y))
            self.apply()
        self.last=xy
