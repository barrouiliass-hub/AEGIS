"""Interactive local Panda3D command center. Simulation remains authoritative."""
from dataclasses import replace
from datetime import datetime
import json
import math
import os
import time
from pathlib import Path
import numpy as np
# Windows: load the CPU runtime before Panda3D creates an OpenGL context.
# Late torch import after context creation can fail initializing c10.dll (WinError 1114).
import torch
from panda3d.core import (loadPrcFileData, Point2, Point3, PNMImage, LineSegs,
                         ClockObject, TextNode, Filename, StringStream, AmbientLight, DirectionalLight)
from direct.showbase.ShowBase import ShowBase
from aegis.simulation.environment import Environment
from aegis.config import BASE_MODES, FINAL_MODES, FLEET_MODES
from aegis.evaluation.metrics import measure
from aegis.simulation.presets import PRESETS, configure_preset
from .terrain_renderer import Landscape
from .vehicle_renderer import vehicle, station
from .fire_renderer import Effects
from .camera import OrbitCamera
from .dashboard import Dashboard
from .ai_overlay import RiskOverlay,AIInspector
from .benchmark_view import BenchmarkView
from .tactical import TacticalLayers
from .strategy_explorer import StrategyExplorer

ROOT=Path(__file__).resolve().parents[2]


class Application(ShowBase):
    def __init__(self,config,quality='medium',offscreen=False,benchmark=False):
        loadPrcFileData('', 'win-size 1280 720\nwindow-title AEGIS | Wildfire Operations\naudio-library-name null\nshow-frame-rate-meter false\nframebuffer-multisample false\nsync-video false\nmodel-cache-models false\nmodel-cache-textures false\n')
        super().__init__(windowType='offscreen' if offscreen else None)
        if not self.win:
            raise RuntimeError('Panda3D could not create a graphics window')
        self.disableMouse()
        self.setBackgroundColor(.067,.100,.109,1)
        self.camLens.setFov(53)
        self.camLens.setNearFar(.2,500)
        font_path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/'segoeui.ttf'
        self.font = (self.loader.loadFont(str(Filename.fromOsSpecific(str(font_path.resolve()))), okMissing=True)
                     if font_path.exists() else None)
        if self.font is None:
            self.font = TextNode.getDefaultFont()
        self.quality_name=quality
        self.quality=json.loads((ROOT/'config/graphics.yaml').read_text())[quality]
        self.env=Environment(config)
        self.paused=True
        self.rate=2.
        self.accumulator=0.
        self.drag=None
        self.armed=False
        self.replay_index=None
        self.loaded_replay=False
        self.selected=0
        self.dashboard=None
        self.syncing_controls=False
        self.scene=None
        self.last_time=-1
        self.heatmap_visible=False
        self.risk_opacity=.9
        self.routes_visible=self.sectors_visible=self.presentation=False
        self.compared={}
        self.compare_metrics={}
        self.viewport=None
        self.window_aspect=0.
        self.inspector_visible=False
        self.overlay_predictor=None
        self.forecast_horizon=5
        self.compare_modes=('traditional','standard_v3','predictive_v3')
        selection_path=ROOT/'experiments/m04b/frozen-selection.json'
        if selection_path.exists():
            selection=json.loads(selection_path.read_text(encoding='utf-8'))
            candidates=selection['validation']
            candidate=selection['recommended']
            if candidate=='traditional':
                candidate=max((m for m in candidates if m in FLEET_MODES and m not in ('clone_v4','reference_v4')),
                              key=lambda m:candidates[m]['preservation']['mean'])
            self.compare_modes=('traditional','standard_v3',candidate)
        self.build_scene()
        self.orbit=OrbitCamera(self,config.size)
        self.dashboard=Dashboard(self)
        self.inspector=AIInspector(self)
        self.explorer=StrategyExplorer(self)
        self.benchmarks=BenchmarkView(self,ROOT/'experiments/m03/final_benchmark.json')
        self.arrange_layout()
        self.accept('h',self.toggle_heatmap)
        self.accept('j',self.next_horizon)
        self.accept('e',self.explorer.toggle)
        self.accept('i',self.toggle_inspector)
        self.accept('l',self.toggle_routes)
        self.accept('g',self.toggle_sectors)
        self.accept('p',self.toggle_presentation)
        self.accept('c',self.toggle_comparison)
        self.accept('b',self.toggle_benchmarks)
        self.accept('[',self.change_opacity,[-.15])
        self.accept(']',self.change_opacity,[.15])
        self.accept('mouse3',self.set_drag,['orbit'])
        self.accept('mouse3-up',self.set_drag,[None])
        self.accept('mouse2',self.set_drag,['pan'])
        self.accept('mouse2-up',self.set_drag,[None])
        self.accept('wheel_up',self.zoom,[.9])
        self.accept('wheel_down',self.zoom,[1.1])
        self.accept('mouse1',self.pick)
        self.accept('space',self.toggle)
        self.accept('r',self.orbit.reset)
        self.accept('t',self.overview)
        self.accept('escape',self.userExit)
        self.globalClock=ClockObject.getGlobalClock()
        if not benchmark:
            self.globalClock.setMode(ClockObject.MLimited)
            self.globalClock.setFrameRate(60)
        self.taskMgr.add(self.update_frame,'aegis frame')
        self.show_snapshot(self.env.snapshot())

    def build_scene(self):
        if self.scene:
            self.scene.removeNode()
        self.scene=self.render.attachNewNode('mission world')
        ambient=AmbientLight('sky fill');ambient.setColor((.76,.82,.84,1))
        self.scene.setLight(self.scene.attachNewNode(ambient))
        sun=DirectionalLight('sun');sun.setColor((.78,.69,.52,1))
        sunlight=self.scene.attachNewNode(sun);sunlight.setHpr(-35,-55,0)
        self.scene.setLight(sunlight)
        snapshot=self.env.snapshot()
        self.landscape=Landscape(self.scene,snapshot,self.quality)
        self.vehicles=[vehicle(self.scene,u.identifier) for u in self.env.units]
        for r,c in self.env.stations:
            station(self.scene,c,r,self.landscape.height(c,r))
        self.effects=Effects(self.scene,self.quality)
        for root,_,_ in self.effects.pool:
            root.setLightOff()
        lines=LineSegs('selected unit ring')
        lines.setColor(.4,.95,.8,1)
        lines.setThickness(2)
        for i in range(33):
            a=i*np.pi/16
            p=(np.cos(a)*.7,np.sin(a)*.7,.08)
            lines.moveTo(*p) if i==0 else lines.drawTo(*p)
        self.selection=self.scene.attachNewNode(lines.create())
        self.wind=self.scene.attachNewNode('wind indicator')
        w=LineSegs()
        w.setColor(.6,.86,.9,1);w.setThickness(3)
        w.moveTo(-2,0,0);w.drawTo(2,0,0);w.drawTo(1,.55,0)
        w.moveTo(2,0,0);w.drawTo(1,-.55,0)
        self.wind.attachNewNode(w.create())
        self.wind.setPos(self.env.state.size/2,self.env.state.size-2,11)
        self.display=snapshot
        self.last_time=-1
        self.risk_overlay=RiskOverlay(self.scene)
        self.tactical=TacticalLayers(self.scene)

    def show_snapshot(self,snapshot):
        self.display=snapshot
        self.landscape.update(snapshot)
        self.effects.update(snapshot,self.landscape)
        self.wind.setH(snapshot['weather']['direction'])
        self.risk_overlay.update(snapshot,self.landscape,self.heatmap_visible,self.risk_opacity)
        self.tactical.update(snapshot,self.landscape,self.routes_visible,self.sectors_visible)
        self.last_time=snapshot['time']

    def arrange_layout(self):
        self.window_aspect=self.getAspectRatio()
        self.dashboard.arrange()
        self.inspector.root.setSx(self.window_aspect/(16/9))
        self.explorer.root.setSx(self.window_aspect/(16/9))
        left,right=(.011,.989) if self.presentation else (.212,.788)
        if self.presentation and self.inspector_visible:
            right=.788
        self.viewport=(left,right,.317 if self.compared else .104,.808 if self.presentation else .817)
        region=self.camNode.getDisplayRegion(0)
        region.setDimensions(*self.viewport)
        ratio=self.window_aspect*(right-left)/(self.viewport[3]-self.viewport[2])
        vertical_fov=45
        horizontal_fov=2*math.degrees(math.atan(math.tan(math.radians(vertical_fov/2))*ratio))
        self.camLens.setFov(horizontal_fov,vertical_fov)

    def map_pointer(self):
        if self.mouseWatcherNode is None or not self.mouseWatcherNode.hasMouse() or self.benchmarks.root or self.explorer.visible:
            return None
        pointer=self.mouseWatcherNode.getMouse()
        x,y=(pointer.x+1)/2,(pointer.y+1)/2
        l,r,b,t=self.viewport
        if l<x<r and b<y<t:
            return Point2(2*(x-l)/(r-l)-1,2*(y-b)/(t-b)-1)
        return None

    def set_drag(self,mode):
        self.drag=mode if self.map_pointer() is not None else None

    def zoom(self,factor):
        if self.map_pointer() is not None:
            self.orbit.zoom(factor)

    def toggle_presentation(self):
        self.presentation=not self.presentation
        self.arrange_layout()

    def explorer_toggle(self):
        self.explorer.toggle()

    def toggle_routes(self):
        self.routes_visible=not self.routes_visible
        self.show_snapshot(self.display)

    def toggle_sectors(self):
        self.sectors_visible=not self.sectors_visible
        self.show_snapshot(self.display)

    def change_opacity(self,delta):
        self.risk_opacity=max(.15,min(1.,self.risk_opacity+delta))
        self.show_snapshot(self.display)

    def toggle_benchmarks(self):
        if self.benchmarks.root:
            self.benchmarks.close()
            return
        try:
            self.benchmarks.open()
        except (OSError,ValueError,KeyError) as error:
            self.dashboard.set_text('notice',f'Saved benchmark unavailable · {error}'[:105])
            return
        self.paused=True

    def recreate_comparison(self,config):
        primary=config.mode if config.mode in self.compare_modes else 'traditional'
        new={mode:Environment(replace(config,mode=mode)) for mode in self.compare_modes}
        self.compared=new
        self.env=new[primary]
        self.collect_comparison()

    def collect_comparison(self):
        self.compare_metrics={mode:(env.time,measure(env)) for mode,env in self.compared.items()}

    def toggle_comparison(self):
        if self.compared:
            self.compared={}
            self.compare_metrics={}
        else:
            try:
                self.recreate_comparison(self.env.config)
            except (FileNotFoundError,ValueError) as error:
                self.dashboard.set_text('notice',str(error)[:105])
                return
            self.reset_display()
        self.arrange_layout()

    def view_compared(self,mode):
        if mode in self.compared:
            self.env=self.compared[mode]
            self.replay_index=None
            self.loaded_replay=False
            self.refresh_forecast()
            self.show_snapshot(self.env.snapshot())

    def advance(self):
        for env in self.compared.values() if self.compared else (self.env,):
            env.step()
        if self.compared:
            self.collect_comparison()

    def overview(self):
        self.orbit.pitch=88
        self.orbit.apply()

    def focus(self,index):
        self.selected=index
        r,c=self.display['units'][index]['position']
        self.orbit.target=Point3(c,r,self.landscape.height(c,r))
        self.orbit.distance=16
        self.orbit.apply()

    def toggle(self):
        if self.replay_index is not None:
            self.go_live()
        self.paused=not self.paused

    def single_step(self):
        if self.replay_index is not None:
            self.go_live()
        self.paused=True
        self.advance()
        self.refresh_forecast()
        self.show_snapshot(self.env.snapshot())

    def reset(self):
        if self.compared:
            self.recreate_comparison(self.env.config)
        else:
            self.env.reset()
        self.reset_display()

    def reset_display(self):
        self.paused=True
        self.replay_index=None
        self.loaded_replay=False
        self.accumulator=0
        self.build_scene()
        self.refresh_forecast()
        self.show_snapshot(self.env.snapshot())
        self.syncing_controls=True
        try:
            for key,value in (('direction',self.env.weather.direction),('wind_speed',self.env.weather.speed),
                              ('moisture',float(self.env.state.moisture.mean()))):
                self.dashboard.sliders[key]['value']=value
        finally:
            self.syncing_controls=False

    def regenerate(self):
        self.load_scenario(replace(self.env.config,seed=self.env.config.seed+1,preset=None))

    def next_preset(self):
        options=list(PRESETS)
        current=self.env.config.preset
        key=options[(options.index(current)+1)%len(options)] if current else options[0]
        self.load_scenario(configure_preset(self.env.config,key))

    def load_scenario(self,config):
        if self.compared:
            self.recreate_comparison(config)
        else:
            self.env=Environment(config)
        self.reset_display()

    def switch_mode(self):
        if self.compared:
            modes=list(self.compared)
            self.view_compared(modes[(modes.index(self.env.config.mode)+1)%len(modes)])
            return
        modes=(*BASE_MODES[:2],*FINAL_MODES,*BASE_MODES[2:],*FLEET_MODES)
        mode=modes[(modes.index(self.env.config.mode)+1)%len(modes)]
        try:
            replacement=Environment(replace(self.env.config,mode=mode))
        except (FileNotFoundError,ValueError) as error:
            self.env.log(str(error))
            self.dashboard.texts['notice']['text']=str(error)[:105]
            return
        self.env=replacement
        self.reset_display()

    def toggle_inspector(self):
        if self.display['mode'] in FLEET_MODES:
            self.explorer.toggle()
            return
        self.inspector_visible=not self.inspector_visible
        self.arrange_layout()

    def toggle_heatmap(self):
        self.heatmap_visible=not self.heatmap_visible
        if self.heatmap_visible and self.replay_index is None:self.refresh_forecast()
        self.show_snapshot(self.display if self.replay_index is not None else self.env.snapshot())

    def next_horizon(self):
        if self.replay_index is not None:
            self.dashboard.set_text('notice','History displays the forecast recorded at that tick')
            return
        horizons=(5,15,30)
        self.forecast_horizon=horizons[(horizons.index(self.forecast_horizon)+1)%len(horizons)]
        self.heatmap_visible=True
        self.refresh_forecast()
        self.show_snapshot(self.env.snapshot())

    def refresh_forecast(self):
        if not self.heatmap_visible:return
        previous=self.env.prediction_meta or {}
        if (previous.get('horizon',5)==self.forecast_horizon and self.env.prediction_tick is not None
                and self.env.time-self.env.prediction_tick<4):return
        try:
            from aegis.prediction.horizons import ForecastFamily
            from aegis.prediction.service import PredictionService
            if self.overlay_predictor is None:
                try:
                    self.overlay_predictor=ForecastFamily()
                except FileNotFoundError:
                    self.overlay_predictor=PredictionService()
            horizon=self.forecast_horizon
            if isinstance(self.overlay_predictor,ForecastFamily):
                self.env.prediction=self.overlay_predictor.predict(self.env,horizon)
                model=self.overlay_predictor.identity(horizon)
            elif horizon==5:
                self.env.prediction=self.overlay_predictor.predict(self.env)
                model=self.overlay_predictor.name
            else:
                raise ValueError(f'{horizon}-tick artifact is unavailable')
            self.env.prediction_tick=self.env.time
            self.env.prediction_meta={'horizon':horizon,'model':model}
            self.env.recorder.replace_latest(self.env.snapshot())
        except (FileNotFoundError,ValueError) as error:
            self.heatmap_visible=False
            self.dashboard.texts['notice']['text']=str(error)[:105]

    def weather_changed(self):
        if not self.dashboard or self.syncing_controls or len(self.dashboard.sliders)<3 or self.replay_index is not None:
            return
        d=self.dashboard.sliders
        direction,speed,moisture = (d[k]['value'] for k in ('direction','wind_speed','moisture'))
        current=self.env.weather
        if abs(current.direction-direction)<1e-5 and abs(current.speed-speed)<1e-5 and abs(float(self.env.state.moisture.mean())-moisture)<1e-5:
            return
        for env in self.compared.values() if self.compared else (self.env,):
            env.set_weather(direction,speed,moisture)
        self.refresh_forecast()
        self.show_snapshot(self.env.snapshot())

    def set_rate(self):
        if self.dashboard and 'rate' in self.dashboard.sliders:
            self.rate=self.dashboard.sliders['rate']['value']

    def arm_ignition(self):
        self.go_live()
        self.armed=not self.armed
        self.dashboard.buttons['ignite']['text']='Click terrain' if self.armed else 'Place ignition'

    def pick(self):
        mouse=self.map_pointer()
        if mouse is None:
            return
        cell=self.locate_cell(mouse)
        if cell is not None:
            self.inspect_cell(cell)

    def locate_cell(self, viewport_pointer):
        near,far=Point3(),Point3()
        if not self.camLens.extrude(viewport_pointer,near,far):
            return None
        start=self.render.getRelativePoint(self.cam,near)
        end=self.render.getRelativePoint(self.cam,far)
        direction=(end-start).normalized()
        for distance in np.arange(0,180,.12):
            point=start+direction*float(distance)
            if 0<=point.x<self.env.state.size-1 and 0<=point.y<self.env.state.size-1:
                if point.z<=self.landscape.height(point.x,point.y)+.12:
                    return int(round(point.y)),int(round(point.x))
        return None

    def inspect_cell(self, cell):
        r,c=cell
        if self.armed:
            results=[env.ignite(cell) for env in self.compared.values()] if self.compared else [self.env.ignite(cell)]
            if not any(results):
                self.dashboard.set_text('notice','Ignition rejected · select a healthy forest cell')
            self.refresh_forecast()
            self.env.recorder.replace_latest(self.env.snapshot())
            self.armed=False
            self.dashboard.buttons['ignite']['text']='Place ignition'
            if self.compared:
                self.collect_comparison()
            self.show_snapshot(self.env.snapshot())
        else:
            distances=[np.hypot(u['position'][0]-r,u['position'][1]-c) for u in self.display['units']]
            if min(distances)<3:
                self.selected=int(np.argmin(distances))
            if self.heatmap_visible and self.display.get('prediction') is not None:
                probability=self.display['prediction'][r][c]
                self.dashboard.set_text('notice',f'Cell ({r}, {c}) · forecast {100*probability:.1f}% · T{self.display["prediction_tick"]:03}')

    def replay_move(self,delta):
        self.paused=True
        current=len(self.env.recorder)-1 if self.replay_index is None else self.replay_index
        self.replay_index=max(0,min(len(self.env.recorder)-1,current+delta))
        self.show_snapshot(self.env.recorder.get(self.replay_index))

    def go_live(self):
        if self.loaded_replay:
            from aegis.timeline.recorder import Recorder
            self.env.recorder=Recorder(self.env.config.record_limit)
            self.env.recorder.record(self.env.snapshot())
            self.loaded_replay=False
        self.replay_index=None
        self.show_snapshot(self.env.snapshot())

    def open_recording(self,recorder):
        self.env.recorder=recorder
        self.loaded_replay=True
        self.paused=True
        self.replay_index=len(recorder)-1
        self.show_snapshot(recorder.get(-1))

    def save_replay(self):
        Path('output').mkdir(exist_ok=True)
        path=Path('output')/f'mission-{datetime.now():%Y%m%d-%H%M%S-%f}.aegis'
        self.env.recorder.save(path,self.env.config.as_dict())
        self.dashboard.set_text('notice',f'Saved {path.name}')

    def screenshot(self,path):
        for _ in range(3):
            self.graphicsEngine.renderFrame()
        image=PNMImage()
        stream=StringStream()
        if not self.win.getScreenshot(image) or not image.write(stream,'screenshot.png'):
            raise RuntimeError('Screenshot capture failed')
        Path(path).write_bytes(stream.getData())

    def update_frame(self,task):
        dt=min(.25,max(0,self.globalClock.getDt()))
        if not self.paused and self.replay_index is None:
            self.accumulator+=dt*self.rate
            while self.accumulator>=1:
                self.advance()
                self.accumulator-=1
            if self.last_time!=self.env.time:
                self.refresh_forecast()
                self.show_snapshot(self.env.snapshot())
        if self.getAspectRatio()!=self.window_aspect:
            self.arrange_layout()
        self.orbit.update()
        for node,u in zip(self.vehicles,self.display['units']):
            r,c=u['position']
            target=Point3(c,r,self.landscape.height(c,r)+.08)
            if self.replay_index is not None or self.paused or node.getPos().lengthSquared()==0:
                node.setPos(target)
            else:
                current=node.getPos()
                node.setPos(current+(target-current)*min(1,dt*8))
                delta=target-current
                if delta.lengthSquared()>.01:
                    node.setH(-np.degrees(np.arctan2(delta.x,delta.y)))
        self.selection.setPos(self.vehicles[self.selected].getPos())
        self.effects.animate(task.time,self.display['weather'])
        self.dashboard.update(self.display,self.replay_index is not None,self.paused,self.globalClock.getAverageFrameRate())
        self.inspector.update(self.display,self.inspector_visible)
        self.explorer.update(self.display)
        return task.cont


def graphics_check(config,quality='medium',frames=180,onscreen=False):
    started=time.perf_counter()
    app=Application(config,quality,offscreen=not onscreen,benchmark=True)
    startup=time.perf_counter()-started
    initial=app.env.snapshot()
    for _ in range(3):
        app.taskMgr.step()
    assert app.env.snapshot()==initial, 'GUI initialization must not mutate simulation'
    app.dashboard.buttons['run']['command']()
    assert not app.paused
    app.dashboard.buttons['run']['command']()
    assert app.paused
    app.dashboard.buttons['ignite']['command']()
    assert app.armed
    app.dashboard.buttons['ignite']['command']()
    assert not app.armed
    # Exercise actual GUI commands and scene integration through DirectGUI callbacks.
    app.dashboard.buttons['step']['command']()
    assert app.env.time==1
    app.dashboard.sliders['wind_speed']['value']=5
    app.weather_changed()
    assert app.env.weather.speed==5
    app.dashboard.sliders['rate']['value']=4
    app.set_rate()
    assert app.rate==4
    app.dashboard.buttons['select1']['command']()
    assert app.selected==1
    app.orbit.reset();app.overview();app.orbit.reset()
    for p in ((14,15),(15,15),(16,15),(17,16),(19,20)):
        app.env.ignite(p)
    for _ in range(12):
        app.single_step()
    live_time=app.env.time
    app.replay_move(-3)
    assert app.env.time==live_time and app.display['time']<live_time
    app.go_live()
    app.save_replay()
    # Use an active fire view for evidence rather than a possibly contained scene.
    for p in ((18,16),(18,17),(19,17),(20,17),(20,18),(21,18)):
        app.env.ignite(p)
    app.show_snapshot(app.env.snapshot())
    for _ in range(12):
        app.taskMgr.step()
    Path('output').mkdir(exist_ok=True)
    app.screenshot(f'output/aegis_{quality}.png')
    screenshot_step=app.env.time
    screenshot_burning=app.display['metrics']['burning']
    import psutil
    initial_rss=psutil.Process().memory_info().rss/1024**2
    samples=[]
    for frame in range(frames):
        before=time.perf_counter()
        if frame%30==0:
            if frame%300==0:
                app.env.ignite((22+(frame//300)%5,18))
            app.single_step()
        app.taskMgr.step()
        samples.append(time.perf_counter()-before)
    gsg=app.win.getGsg()
    result={'quality':quality,'frames':frames,'startup_seconds':startup,'fps':frames/sum(samples),
            'p95_frame_ms':float(np.percentile(samples,95)*1000),'rss_mb':psutil.Process().memory_info().rss/1024**2,
            'renderer':gsg.getDriverRenderer(),'vendor':gsg.getDriverVendor(),
            'window_type':'onscreen' if onscreen else 'offscreen','initial_rss_mb':initial_rss,
            'simulation_steps':app.env.time,'screenshot_step':screenshot_step,'screenshot_burning':screenshot_burning,
            'gui_checks':['GUI warmup isolation','start/pause/resume','ignition arming','step','weather','speed','focus','camera','replay isolation','save replay']}
    app.reset();assert app.env.time==0
    expected=['traditional','none','dqn','predictive']
    next_mode=expected[(expected.index(app.env.config.mode)+1)%len(expected)]
    app.switch_mode();assert app.env.config.mode==next_mode
    app.regenerate();assert app.env.config.seed==config.seed+1
    result['gui_checks']+=['reset','mode switch','regenerate']
    Path(f'output/graphics_{quality}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    app.destroy()
    return result
