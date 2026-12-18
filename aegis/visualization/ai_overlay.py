"""Recorded learned probabilities and actual policy outputs; no generated reasoning."""
import numpy as np
from direct.gui.DirectGui import DirectFrame,DirectLabel
from panda3d.core import TransparencyAttrib,TextNode
from .geometry import Mesh
from .dashboard import BG,INK,ACCENT


class RiskOverlay:
    def __init__(self,parent):
        self.parent=parent;self.node=None
        self.key=None

    def update(self,snapshot,landscape,visible,opacity=.9):
        values=snapshot.get('prediction')
        if not visible or values is None:
            if self.node:self.node.hide()
            return
        p=np.asarray(values,dtype=np.float32)
        masked=np.where(np.asarray(snapshot['arrays']['status'])==0,p,0)
        key=(snapshot.get('prediction_tick'),masked.tobytes())
        if self.key==key and self.node:
            self.node.show();self.node.setAlphaScale(opacity)
            return
        if self.node:self.node.removeNode()
        self.key=key
        mesh=Mesh()
        for r,c in np.argwhere(masked>=.01):
            risk=float(masked[r,c]);color=(1,.85*(1-risk),.095,.40+.45*risk)
            points=[(c+dx,r+dy,landscape.height(c+dx,r+dy)+.10) for dx,dy in ((-.48,-.48),(.48,-.48),(.48,.48),(-.48,.48))]
            mesh.quad(*points,color)
        self.node=self.parent.attachNewNode(mesh.node('learned ignition risk'))
        self.node.setTransparency(TransparencyAttrib.MAlpha);self.node.setTwoSided(True);self.node.setLightOff()
        self.node.setDepthWrite(False)
        self.node.setAlphaScale(opacity)


class AIInspector:
    def __init__(self,app):
        self.root=DirectFrame(parent=app.aspect2d,frameSize=(1.04,1.778,-.798,.809),frameColor=BG)
        self.title=DirectLabel(parent=self.root,text='AI DECISION INSPECTOR',pos=(1.12,0,.715),scale=.034,
                              text_fg=ACCENT,text_align=TextNode.ALeft,frameColor=(0,0,0,0),text_font=app.font)
        self.body=DirectLabel(parent=self.root,text='',pos=(1.12,0,.606),scale=.033,
                             text_fg=INK,text_align=TextNode.ALeft,frameColor=(0,0,0,0),text_font=app.font)
        self.root.hide()
        self.last_text=None
        self.was_visible=False

    def update(self,snapshot,visible):
        if visible!=self.was_visible:
            self.root.show() if visible else self.root.hide()
            self.was_visible=visible
        if not visible:return
        ai=snapshot.get('ai') or {}
        if not ai:
            self.body['text']='No learned decision in this frame.\nSelect a trained DQN mode.\n\nI: return to mission telemetry'
            return
        d=ai['decoded'];sector=d.get('sector')
        policy=ai.get('algorithm','dqn')
        is_ppo=policy=='ppo'
        display_name='Maskable PPO' if is_ppo else 'DQN'
        variant='Predictive' if ai['controller'].startswith('predictive') else 'Standard'
        vehicle=d.get('vehicle')
        lines=[f'{variant} {display_name}',f"Tick {ai['tick']:03} · action {ai['action']} · {d['command']}",
               f'Engine {vehicle+1:02}' if vehicle is not None else 'Fleet command',
               'Accepted' if d['valid'] else 'Rejected · unavailable option']
        if d.get('target') is not None:
            lines.append(f'Target {tuple(d["target"])} · sector {sector}')
        if sector is not None:
            row=ai['sectors'][sector]
            lines += [f'S{sector} · active {row[0]*100:.1f}% · fuel {row[4]:.2f}',
                      f'5-tick risk mean/max {row[8]*100:.1f}/{row[9]*100:.1f}%' if variant=='Predictive' else 'Current-state inputs']
        actual_unit=snapshot['units'][vehicle] if vehicle is not None else None
        if actual_unit:
            lines.append(f'Now {actual_unit["status"].lower()} · {actual_unit["water"]:.0f} water u')
        lines += ['', 'POLICY PROBABILITIES' if is_ppo else 'ESTIMATED Q VALUES']
        if is_ppo:
            lines += [f"{ai['feasible']} feasible · critic value {ai['critic']:+.2f}"]
            lines += [f"Action {entry['action']:02}    {entry['score']*100:5.1f}%" for entry in ai['ranked_actions'][:4]]
        else:
            leaders=ai.get('top_q') or [{'action':entry['action'],'q':entry['score']} for entry in ai['ranked_actions']]
            lines += [f"Action {entry['action']:02}    {entry['q']:+.3f}" for entry in leaders[:4]]
            lines.append('Estimates of discounted returns')
        lines += ['', 'REWARD · LAST INTERVAL']
        parts=ai['reward_components']
        for keys in (('damage','fuel'),('water','travel'),('invalid','reassignment'),('preservation','threat')):
            fields=[f'{name} {parts[name]:+.3f}' for name in keys if name in parts]
            if fields:lines.append('  /  '.join(fields))
        lines += [f"Mission return {ai['total_reward']:+.2f}",'',
                  f"Checkpoint {ai['training_decisions']:,} decisions",
                  f"{ai['model'].split('/')[-1]} · {ai['inference_ms']:.1f} ms", '', 'I · return to fleet display']
        text='\n'.join(lines)
        if text!=self.last_text:
            self.body['text']=text
            self.last_text=text
