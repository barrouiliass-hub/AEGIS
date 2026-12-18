"""Mission console, classroom presentation and synchronized comparison."""
from direct.gui.DirectGui import DirectFrame, DirectLabel, DirectButton, DirectSlider
from panda3d.core import TextNode

from aegis.config import MODE_LABELS
from aegis.simulation.presets import PRESETS

BG=(.044,.070,.082,1)
SURFACE=(.062,.106,.116,1)
EDGE=(.16,.27,.28,1)
INK=(.89,.94,.92,1)
MUTED=(.56,.67,.67,1)
ACCENT=(.51,.84,.76,1)
ORANGE=(.99,.65,.37,1)


class Dashboard:
    def __init__(self, app):
        self.app=app
        self.root=DirectFrame(parent=app.aspect2d,frameColor=(0,0,0,0))
        self.technical=self.root.attachNewNode('technical controls')
        self.presentation=self.root.attachNewNode('presentation controls')
        self.comparison=self.root.attachNewNode('live controller comparison')
        self.texts, self.buttons, self.sliders, self.last = {}, {}, {}, {}
        self.frame((-1.78,1.78,.82,1),self.root)
        self.frame((-1.78,1.78,.816,.822),self.root,EDGE)
        self.label('brand','AEGIS',-1.68,.893,.083,ACCENT)
        self.label('title','Wildfire command',-1.16,.935,.047)
        self.label('mission','',-1.16,.855,.034,MUTED)
        self.button('presentation','Presentation',.33,.914,app.toggle_presentation,.205)
        self.button('compare','Compare live',.77,.914,app.toggle_comparison,.207)
        self.button('benchmarks','Benchmarks',1.23,.914,app.toggle_benchmarks,.22)
        self.label('fps','',1.68,.85,.027,MUTED,align=TextNode.ARight)
        self.frame((-1.78,-1.04,-.79,.805),self.technical)
        self.frame((1.04,1.78,-.79,.805),self.technical)
        self.frame((-1.04,-1.034,-.79,.805),self.technical,EDGE)
        self.frame((1.034,1.04,-.79,.805),self.technical,EDGE)
        self.label('environment','ENVIRONMENT',-1.69,.718,.035,ACCENT,self.technical)
        self.label('seed','',-1.69,.64,.034,INK,self.technical)
        self.button('preset','Next preset',-1.41,.55,app.next_preset,.276,self.technical)
        self.label('wind','',-1.69,.425,.034,INK,self.technical)
        self.slider('direction',-1.41,.35,(0,360),app.env.weather.direction,app.weather_changed)
        self.label('speedlabel','',-1.69,.242,.034,INK,self.technical)
        self.slider('wind_speed',-1.41,.165,(0,20),app.env.weather.speed,app.weather_changed)
        self.label('moisturelabel','',-1.69,.058,.034,INK,self.technical)
        self.slider('moisture',-1.41,-.017,(0,1),float(app.env.state.moisture.mean()),app.weather_changed)
        self.button('ignite','Place ignition',-1.41,-.145,app.arm_ignition,.277,self.technical)
        self.button('regenerate','Next terrain seed',-1.41,-.255,app.regenerate,.277,self.technical)
        self.label('layers','MAP LAYERS',-1.69,-.392,.035,ACCENT,self.technical)
        self.button('routes','Routes [L]',-1.553,-.486,app.toggle_routes,.132,self.technical)
        self.button('sectors','Sectors [G]',-1.266,-.486,app.toggle_sectors,.139,self.technical)
        self.button('heatmap','Risk [H]',-1.553,-.591,app.toggle_heatmap,.132,self.technical)
        self.button('horizon','Horizon [J]',-1.266,-.591,app.next_horizon,.139,self.technical)
        self.button('inspector','AI [I]',-1.553,-.696,app.toggle_inspector,.132,self.technical)
        self.button('explorer','Explorer [E]',-1.266,-.696,app.explorer_toggle,.139,self.technical)
        self.label('unitstitle','RESPONSE UNITS',1.12,.718,.035,ACCENT,self.technical)
        self.waterbars=[]
        for i in range(3):
            y=.615-i*.272
            self.label(f'unit{i}','',1.12,y,.034,INK,self.technical)
            self.frame((1.12,1.69,y-.177,y-.153),self.technical,EDGE)
            self.waterbars.append(self.frame((1.12,1.69,y-.177,y-.153),self.technical,ACCENT))
            self.button(f'select{i}','Focus',1.59,y-.012,lambda i=i:app.focus(i),.10,self.technical)
        self.label('metricstitle','MISSION TOTALS',1.12,-.228,.034,ACCENT,self.technical)
        self.label('metrics','',1.12,-.312,.037,INK,self.technical)
        self.label('events','',1.12,-.579,.028,MUTED,self.technical)

        self.frame((-1.78,1.78,-1,-.802),self.root)
        self.frame((-1.78,1.78,-.803,-.797),self.root,EDGE)
        self.button('run','Start',-1.47,-.879,app.toggle,.20)
        self.button('step','Step',-1.10,-.879,app.single_step,.14)
        self.button('reset','Reset',-.80,-.879,app.reset,.14)
        self.button('modebutton','Controller',-.41,-.879,app.switch_mode,.22)
        self.button('prev','Back',.0,-.879,lambda:app.replay_move(-1),.134)
        self.button('next','Next',.282,-.879,lambda:app.replay_move(1),.134)
        self.button('live','Live',.565,-.879,app.go_live,.134)
        self.button('save','Save replay',.93,-.879,app.save_replay,.19)
        self.label('rate','',1.18,-.89,.031)
        self.slider('rate',1.56,-.882,(.5,8),2,app.set_rate,.115,self.root)
        self.label('timeline','',-1.67,-.965,.030,MUTED)
        self.label('hint','Right drag orbit   ·   Middle drag pan   ·   Wheel zoom   ·   R reset   ·   T overhead',
                   1.68,-.965,.027,MUTED,align=TextNode.ARight)

        self.frame((-1.02,1.02,.635,.805),self.technical)
        self.label('forest','',-.95,.723,.047,ACCENT,self.technical)
        self.label('fires','',-.22,.723,.047,ORANGE,self.technical)
        self.label('water','',.35,.723,.047,INK,self.technical)
        self.label('forestlabel','PRESERVED',-.95,.653,.025,MUTED,self.technical)
        self.label('fireslabel','ACTIVE CELLS',-.22,.653,.025,MUTED,self.technical)
        self.label('waterlabel','WATER USED',.35,.653,.025,MUTED,self.technical)
        self.label('forecast','',-.96,-.638,.027,ORANGE,self.technical)
        self.label('notice','',-.98,-.769,.027,ORANGE)

        self.frame((-1.78,1.78,.62,.805),self.presentation)
        self.label('stage_metrics','',-1.65,.719,.061,ACCENT,self.presentation)
        self.button('stage_preset','Next preset',.46,.714,app.next_preset,.20,self.presentation)
        self.button('stage_heat','Forecast',.91,.714,app.toggle_heatmap,.21,self.presentation)
        self.button('stage_ai','AI inspector',1.39,.714,app.toggle_inspector,.22,self.presentation)
        self.label('stage_forecast','',-1.64,-.68,.04,ORANGE,self.presentation)
        self.presentation.hide()

        self.frame((-1.025,1.025,-.79,-.37),self.comparison,BG)
        self.label('live_heading','LIVE PAIRED COMPARISON',-.95,-.44,.030,ACCENT,self.comparison)
        for i, mode in enumerate(app.compare_modes):
            x=-.685+i*.675
            self.button('view_'+mode,MODE_LABELS[mode],x,-.525,lambda mode=mode:app.view_compared(mode),.306,self.comparison)
            self.label('pair_'+mode,'',x,-.616,.032,INK,self.comparison,TextNode.ACenter)
        self.comparison.hide()

    def frame(self, bounds, parent, color=BG):
        return DirectFrame(parent=parent,frameColor=color,frameSize=bounds)

    def label(self,key,text,x,y,scale,color=INK,parent=None,align=TextNode.ALeft):
        self.texts[key]=DirectLabel(parent=parent or self.root,text=text,pos=(x,0,y),scale=scale,
                                   frameColor=(0,0,0,0),text_fg=color,text_align=align,text_font=self.app.font)

    def button(self,key,text,x,y,command,halfwidth=.27,parent=None):
        self.buttons[key]=DirectButton(parent=parent or self.root,text=text,pos=(x,0,y),text_scale=.035,
            text_fg=INK,text_pos=(0,-.011),text_font=self.app.font,frameSize=(-halfwidth,halfwidth,-.045,.045),
            frameColor=SURFACE,relief=1,command=command)

    def slider(self,key,x,y,range_,value,command,scale=.267,parent=None):
        self.sliders[key]=DirectSlider(parent=parent or self.technical,pos=(x,0,y),scale=scale,range=range_,value=value,
                                      frameColor=EDGE,thumb_frameColor=ACCENT,command=command)

    def set_text(self, key, value):
        if self.last.get(key)!=value:
            self.texts[key]['text']=value
            self.last[key]=value

    def arrange(self):
        scale=self.app.getAspectRatio()/(16/9)
        self.root.setSx(scale)
        self.technical.hide() if self.app.presentation else self.technical.show()
        self.presentation.show() if self.app.presentation else self.presentation.hide()
        self.comparison.show() if self.app.compared else self.comparison.hide()

    def update(self,snapshot,replay,paused,fps):
        metrics,weather=snapshot['metrics'],snapshot['weather']
        state='History' if replay else 'Paused' if paused else 'Running'
        preset=PRESETS.get(snapshot.get('preset'))
        mission=preset.name if preset else 'Generated forest'
        direction=('E','NE','N','NW','W','SW','S','SE')[int((weather['direction']+22.5)//45)%8]
        forecast=''
        if self.app.heatmap_visible:
            stamp=snapshot.get('prediction_tick')
            info=snapshot.get('prediction_meta') or {'horizon':5,'model':'Logistic Regression'}
            forecast='No forecast in this frame' if stamp is None else (
                f'{info["horizon"]}-tick ignition risk · T{stamp:03} · {info["model"]}\n'
                'Fixed weather · no further suppression\n'
                'P < 0.01 hidden   |   yellow 0.01   ·   orange 0.50   ·   red 1.00')
        values={'mission':f'{mission}   /   {MODE_LABELS[snapshot["mode"]]}   /   {state}   /   Tick {snapshot["time"]:03}',
                'fps':f'{fps:.0f} FPS', 'seed':f'{mission} · seed {snapshot["seed"]}',
                'wind':f'Wind direction   {direction} {weather["direction"]:.0f}°',
                'speedlabel':f'Wind strength   {weather["speed"]:.1f}', 'moisturelabel':f'Moisture   {weather["moisture"]*100:.0f}%',
                'rate':f'{self.app.rate:.1f}×', 'forest':f'{metrics["undamaged_percent"]:.1f}%',
                'fires':f'{metrics["burning"]}', 'water':f'{metrics["water_used"]:.0f} u',
                'metrics':f'{metrics["affected"]} affected forest cells\n{metrics["extinguished"]} extinguished cells\n{metrics.get("preventive_wetting",0)} preventive wettings',
                'events':'\n'.join(event[:38] for event in snapshot['events'][-3:]),
                'timeline':f'{state} · {len(self.app.env.recorder)} retained frames · T{snapshot["time"]:03}',
                'forecast':forecast, 'stage_forecast':forecast,
                'stage_metrics':f'{metrics["undamaged_percent"]:.1f}% preserved     {metrics["burning"]} active     {metrics["water_used"]:.0f} water u'}
        for i,unit in enumerate(snapshot['units']):
            action='Intercept' if unit.get('preventative') else 'Suppress'
            target=f'{action} {tuple(unit["assignment"])}' if unit['assignment'] is not None else 'No target'
            values['unit'+str(i)]=f'Engine {i+1:02}\n{unit["status"]}\n{target} · {unit["water"]:.0f} u'
            water=unit['water']/unit['capacity']
            y=.615-i*.272
            if self.last.get(f'waterbar{i}')!=water:
                self.waterbars[i]['frameSize']=(1.12,1.12+.57*max(0,water),y-.177,y-.153)
                self.last[f'waterbar{i}']=water
        if self.app.compared:
            values['live_heading']='LIVE PAIRED COMPARISON' if not replay else 'COMPARISON PAUSED WHILE INSPECTING HISTORY'
            for mode,(tick,m) in self.app.compare_metrics.items():
                status='Active fire' if m['burning'] else 'No active cells'
                values['pair_'+mode] = ('Use Live to see paired metrics' if replay else
                    f'{m["undamaged_percent"]:.1f}% preserved\n{m["burning"]} active · {m["water_used"]:.0f} water u\nT{tick:03} · {status}')
        for key,value in values.items():
            self.set_text(key,value)
        label='Resume' if paused and self.app.env.time else 'Start' if paused else 'Pause'
        if self.buttons['run']['text']!=label:
            self.buttons['run']['text']=label
