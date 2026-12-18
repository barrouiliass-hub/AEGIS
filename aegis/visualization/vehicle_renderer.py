from .geometry import Mesh
from panda3d.core import TextNode


def vehicle(parent, identifier):
    root=parent.attachNewNode(identifier)
    m=Mesh()
    m.box(0,0,.19,.65,1.15,.36,(.72,.11,.08,1))
    m.box(0,.29,.52,.62,.5,.28,(.88,.2,.12,1))
    m.box(0,.3,.68,.64,.36,.12,(.13,.36,.44,1))
    m.box(0,-.23,.55,.49,.48,.17,(.75,.8,.76,1))
    m.box(0,.25,.82,.36,.13,.08,(.95,.64,.18,1))
    m.box(0,-.64,.26,.69,.1,.14,(.76,.78,.72,1))
    m.box(0,.66,.22,.73,.09,.12,(.77,.79,.73,1))
    for x in (-.32,.32):
        m.box(x,0,.44,.05,.94,.075,(.92,.84,.65,1))
        m.box(x*.72,-.26,.71,.048,.52,.065,(.77,.82,.76,1))
        for rung in (-.44,-.33,-.22,-.11):
            m.box(0,rung,.73,.48,.03,.036,(.70,.74,.69,1))
    for x in (-.35,.35):
        for y in (-.36,.37):
            m.box(x,y,.05,.17,.23,.25,(.035,.045,.05,1))
    root.attachNewNode(m.node('fire engine body')).setTwoSided(True)
    label = TextNode(identifier)
    label.setText(identifier.split()[-1])
    label.setAlign(TextNode.ACenter)
    label.setTextColor(.90,.98,1,1)
    label.setCardColor(.035,.09,.11,.95)
    label.setCardAsMargin(.30,.30,.13,.08)
    identification = root.attachNewNode(label)
    identification.setZ(1.25)
    identification.setScale(.53)
    identification.setBillboardPointEye()
    identification.setLightOff()
    return root


def station(parent, x, y, z):
    m=Mesh()
    m.box(x,y,z,.85,.85,.7,(.12,.42,.49,1))
    m.cone(x,y,z+.7,.65,.4,(.62,.74,.68,1))
    m.box(x,y-.44,z+.35,.12,.03,.3,(.85,.94,.82,1))
    m.box(x,y-.44,z+.45,.32,.03,.1,(.85,.94,.82,1))
    return parent.attachNewNode(m.node('water station'))
