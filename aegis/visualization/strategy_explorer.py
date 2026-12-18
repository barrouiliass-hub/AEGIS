"""Display recorded planner data and current fleet status without recomputation."""
from direct.gui.DirectGui import DirectButton, DirectFrame, DirectLabel
from panda3d.core import TextNode

from .dashboard import ACCENT, BG, INK, MUTED, ORANGE, SURFACE


class StrategyExplorer:
    def __init__(self, app):
        self.app=app
        self.visible=False
        self.focus=None
        self.key=None
        self.root=DirectFrame(parent=app.aspect2d,frameSize=(-1.78,1.78,-.8,.813),frameColor=BG,sortOrder=26)
        self.label('Strategy Explorer',-1.62,.69,.070,ACCENT)
        self.subtitle=self.label('',-1.62,.591,.035,MUTED)
        self.summary=self.label('',-1.62,-.687,.032,ORANGE)
        self.detail=self.label('',.13,.47,.042,INK)
        self.rows=[]
        for index in range(5):
            y=.43-index*.204
            button=DirectButton(parent=self.root,text='',pos=(-.81,0,y),frameSize=(-.81,.81,-.077,.088),
                              frameColor=SURFACE,text_font=app.font,text_fg=INK,text_scale=.036,relief=1,
                              command=self.select,extraArgs=[index])
            self.rows.append(button)
        DirectButton(parent=self.root,text='Close [E]',pos=(1.35,0,.694),frameSize=(-.21,.21,-.048,.048),
                     text_scale=.038,text_pos=(0,-.010),text_font=app.font,frameColor=SURFACE,text_fg=INK,
                     command=self.toggle,relief=1)
        self.root.hide()

    def label(self,text,x,y,scale,color):
        return DirectLabel(parent=self.root,text=text,pos=(x,0,y),scale=scale,frameColor=(0,0,0,0),
                           text_fg=color,text_align=TextNode.ALeft,text_font=self.app.font)

    def toggle(self):
        self.visible=not self.visible
        if self.visible:
            self.focus=None
            self.app.paused=True
            self.root.show()
        else:
            self.root.hide()
        self.key=None

    def select(self,index):
        self.focus=index
        self.key=None

    def update(self,snapshot):
        if not self.visible:return
        record=snapshot.get('strategy')
        key=(snapshot['mode'],snapshot['time'],self.focus,id(record))
        if key==self.key:return
        self.key=key
        if not record:
            self.subtitle['text']='No strategy record at this tick. Step in a fleet or planner mode.'
            self.detail['text']='The planner evaluates alternative futures.\nThe hybrid ranks fleet plans with its trained policy.'
            self.summary['text']=''
            for row in self.rows:row.hide()
            return
        selected=record['selected']
        values=record['input']
        self.subtitle['text']=(f'Decision T{record["tick"]:03}  ·  {values["fire"]} active cells  ·  wind {values["wind"]:.0f}° / '
                              f'{values["speed"]:.1f}  ·  {record["latency_ms"]:.1f} ms')
        for i,candidate in enumerate(record['candidates']):
            row=self.rows[i];row.show()
            rollout=candidate.get('rollout')
            if rollout:
                detail=f'{rollout["horizon"]} ticks · {rollout["samples"]} draws · score {rollout["score"]:.2f} ± {rollout["sample_sd"]:.2f}'
            elif candidate.get('policy_probability') is not None:
                detail=f'Learned action probability {candidate["policy_probability"]*100:.1f}%'
            else:
                detail=candidate.get('rejected','Generated fleet plan')
            row['text']=f'{"SELECTED · " if i==selected else ""}{candidate["name"]}\n{detail}'
            row['text_fg']=ACCENT if i==selected else MUTED if candidate.get('rejected') else INK
        chosen=record['candidates'][selected if self.focus is None else self.focus]
        lines=[chosen['name']]
        if chosen.get('rejected'):
            lines.append(chosen['rejected'])
        if chosen.get('rollout'):
            roll=chosen['rollout']
            lines+=['Counterfactual rollout averages',f'{roll["damage"]:.1f} new damaged cells · {roll["water"]:.1f} water u',
                    f'Final one-tick ignition threat {roll["threat"]:.2f}', '']
        for i,order in enumerate(chosen.get('objectives',[])):
            unit=snapshot['units'][i]
            target=f' → {tuple(order["target"])}' if order['target'] is not None else ''
            lines+=[f'Engine {i+1:02}  ·  {order["role"]}{target}',
                    f'  ETA {order["eta"]} ticks · {len(order["route"])} route steps · {unit["water"]:.0f} water u']
            if order['risk'] is not None:
                risk_label='target risk' if order['role']=='intercept' else 'nearby maximum risk'
                lines.append(f'  {order["horizon"]}-tick {risk_label} {100*order["risk"]:.1f}%')
        if record.get('model'):
            lines+=['',f'Checkpoint {record["model"].split("/")[-1]}']
        self.detail['text']='\n'.join(lines)
        previous=record.get('previous_interval')
        self.summary['text']=(f'Fallback · {record["fallback"]}' if record['fallback'] else
            f'Observed previous interval · {previous["new_damage"]} new damaged · {previous["water"]:.0f} water u · '
            f'{previous["suppression"]} extinguished · {previous["wetting"]} wetted' if previous else
            'Click a candidate to inspect its fleet objectives.')
