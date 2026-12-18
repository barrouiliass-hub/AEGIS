"""Small procedural mesh builder. Assets are original, generated locally."""
import math
from functools import lru_cache
from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData,
                         GeomVertexFormat, GeomVertexArrayFormat, InternalName,
                         GeomVertexWriter)


@lru_cache(maxsize=1)
def vertex_format():
    array = GeomVertexArrayFormat()
    array.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
    array.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CNormal)
    array.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.CColor)
    fmt = GeomVertexFormat()
    fmt.addArray(array)
    return GeomVertexFormat.registerFormat(fmt)


class Mesh:
    def __init__(self):
        self.vertices, self.colors, self.faces = [], [], []

    def triangle(self, a, b, c, color):
        self.shaded_triangle(a, b, c, (color, color, color))

    def shaded_triangle(self, a, b, c, colors):
        start = len(self.vertices)
        self.vertices.extend((a, b, c))
        self.colors.extend(colors)
        self.faces.append((start, start+1, start+2))

    def quad(self, a, b, c, d, color):
        self.triangle(a, b, c, color)
        self.triangle(a, c, d, color)

    def cone(self, x, y, z, radius, height, color, sides=6):
        for i in range(sides):
            a, b = i*math.tau/sides, (i+1)*math.tau/sides
            shade = .82+.18*math.cos(a-1)
            col = tuple(v*shade for v in color[:3]) + (color[3],)
            self.triangle((x+radius*math.cos(a), y+radius*math.sin(a), z),
                          (x+radius*math.cos(b), y+radius*math.sin(b), z), (x, y, z+height), col)

    def box(self, x, y, z, w, d, h, color):
        a=(x-w/2,y-d/2,z); b=(x+w/2,y-d/2,z); c=(x+w/2,y+d/2,z); d0=(x-w/2,y+d/2,z)
        e=(a[0],a[1],z+h); f=(b[0],b[1],z+h); g=(c[0],c[1],z+h); j=(d0[0],d0[1],z+h)
        self.quad(e,f,g,j,color)
        dark = tuple(v*.7 for v in color[:3])+(color[3],)
        for q in ((a,b,f,e),(b,c,g,f),(c,d0,j,g),(d0,a,e,j)):
            self.quad(*q,dark)

    def node(self, name):
        # Explicit float colors avoid packed BGRA differences on the Intel driver.
        data = GeomVertexData(name, vertex_format(), Geom.UHStatic)
        data.setNumRows(len(self.vertices))
        v, c, normal = GeomVertexWriter(data, 'vertex'), GeomVertexWriter(data, 'color'), GeomVertexWriter(data, 'normal')
        for i in range(0,len(self.vertices),3):
            a,b,d = self.vertices[i:i+3]
            u = [b[j]-a[j] for j in range(3)]
            w = [d[j]-a[j] for j in range(3)]
            cross = (u[1]*w[2]-u[2]*w[1],u[2]*w[0]-u[0]*w[2],u[0]*w[1]-u[1]*w[0])
            length = max(1e-9,math.sqrt(sum(n*n for n in cross)))
            direction=tuple(n/length for n in cross)
            for k in range(i,i+3):
                v.addData3(*self.vertices[k])
                c.addData4(*self.colors[k])
                normal.addData3(*direction)
        triangles = GeomTriangles(Geom.UHStatic)
        for face in self.faces:
            triangles.addVertices(*face)
        triangles.closePrimitive()
        geom = Geom(data)
        geom.addPrimitive(triangles)
        node = GeomNode(name)
        node.addGeom(geom)
        return node
