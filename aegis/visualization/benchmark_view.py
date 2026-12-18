"""Native summary of genuine saved results with a link to the detailed local report."""
from pathlib import Path
import json
import webbrowser

from direct.gui.DirectGui import DirectButton, DirectFrame, DirectLabel
from panda3d.core import TextNode

from aegis.evaluation.benchmark_artifact import load_benchmark
from .dashboard import ACCENT, BG, EDGE, INK, MUTED, ORANGE, SURFACE


class BenchmarkView:
    def __init__(self, app, path):
        self.path = Path(path)
        self.app = app
        self.root = None

    def open(self):
        if self.root:
            self.root.destroy()
        final=self.path.parents[1]/'m04b'/'final.json'
        current=final.exists()
        data=json.loads(final.read_text(encoding='utf-8')) if current else load_benchmark(self.path)
        self.report=final.with_name('index.html') if current else self.path.with_name('index.html')
        self.root=DirectFrame(parent=self.app.aspect2d, frameSize=(-1.78,1.78,-.799,.815), frameColor=BG,
                              sortOrder=24)
        self.root.setSx(self.app.getAspectRatio()/(16/9))
        self.label('AEGIS 2.0 benchmark center' if current else 'Benchmark center',-1.40,.665,.068,ACCENT)
        subtitle=(f'{len(data["terrains"])} untouched paired terrains · saved experiment' if current else
                  f'{len(data["final_terrains"])} reserved terrains · {len(data["training_seeds"])} training seeds per final policy · saved experiment')
        self.label(subtitle,
                   -1.40,.565,.036,MUTED)
        self.label('FOREST PRESERVED',-.34,.465,.032,MUTED)
        self.label('WATER',.75,.465,.032,MUTED)
        self.label('EXTINGUISHED',1.01,.465,.030,MUTED)
        modes={'none':'No intervention','traditional':'Traditional','random_all':'Random / all','random_feasible':'Random / feasible',
               'standard':'Standard learned','predictive':'Predictive learned'}
        if current:
            modes={'traditional':'Traditional','standard_v3':'Standard PPO · 03','coordinated_v4':'Coordinated',
                   'risk_v4':'Predictive fleet','planner_v4':'Rollout planner','hybrid_v4':'Hybrid PPO'}
        for i,(mode,name) in enumerate(modes.items()):
            y=.355-i*.144
            row=data['summary'][mode]
            color=ORANGE if mode=='traditional' else ACCENT if mode in ('standard','predictive','hybrid_v4') else MUTED
            self.label(name,-1.40,y,.045)
            self.label(f'{row["episodes"]} episodes',-1.40,y-.053,.028,MUTED)
            fraction=row['preservation']['mean']
            DirectFrame(parent=self.root,frameSize=(-.34,.37,y-.017,y+.035),frameColor=EDGE)
            DirectFrame(parent=self.root,frameSize=(-.34,-.34+.71*fraction,y-.017,y+.035),frameColor=color)
            self.label(f'{fraction*100:.1f}%',.42,y,.039,color)
            self.label(f'{row["water"]["mean"]:.0f} u',.75,y,.039)
            suppression='extinguished' if current else 'suppression'
            self.label(f'{row[suppression]["mean"]:.1f}',1.12,y,.039)
        paired=data['against_traditional']['hybrid_v4'] if current else data['paired_predictive_minus_standard']
        low,high=[100*x for x in paired['interval_95']]
        contrast='Hybrid − traditional' if current else 'Predictive − standard'
        self.label(f'{contrast}  {100*paired["mean"]:+.2f} pp   |   95% interval [{low:+.2f}, {high:+.2f}] pp',
                   -1.40,-.55,.036,ACCENT)
        self.button('Detailed results',-.99,-.665,self.open_report)
        self.button('Close',1.07,-.665,self.app.toggle_benchmarks)

    def label(self,text,x,y,scale,color=INK):
        DirectLabel(parent=self.root,text=text,pos=(x,0,y),scale=scale,frameColor=(0,0,0,0),
                    text_fg=color,text_font=self.app.font,text_align=TextNode.ALeft)

    def button(self,text,x,y,command):
        DirectButton(parent=self.root,text=text,pos=(x,0,y),frameSize=(-.36,.36,-.05,.05),
                     frameColor=SURFACE,relief=1,text_scale=.038,text_pos=(0,-.010),text_fg=INK,text_font=self.app.font,command=command)

    def open_report(self):
        target=self.report
        if target.is_file():
            webbrowser.open(target.resolve().as_uri())

    def close(self):
        if self.root:
            self.root.destroy()
            self.root=None
