"""Bounded native evidence and checks of real presentation controls."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import time

STARTED = time.perf_counter()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import psutil
from aegis.config import Config
from aegis.simulation.presets import configure_preset
from aegis.visualization.application import Application
from panda3d.core import Point2, Point3


def check(quality, frames, offscreen, captures):
    output=Path('output/m03')
    output.mkdir(parents=True,exist_ok=True)
    initial=configure_preset(Config(mode='predictive_v3'), 'multiple')
    process=psutil.Process()
    app=Application(initial,quality,offscreen=offscreen,benchmark=True)
    startup=time.perf_counter()-STARTED
    try:
        app.dashboard.buttons['heatmap']['command']()
        app.dashboard.buttons['inspector']['command']()
        overlay_initial=app.display['prediction_tick']
        for _ in range(13):
            app.dashboard.buttons['step']['command']()
        ai=app.display['ai']
        assert ai['algorithm']=='ppo' and ai['decoded']['valid']
        scores=np.array(ai['scores']); mask=np.array(ai['mask'])
        assert np.isclose(scores.sum(),1) and (scores[~mask]==0).all()
        assert app.risk_overlay.node and app.display['prediction_tick']>overlay_initial
        recorded=app.env.snapshot()
        app.replay_move(-3)
        assert app.display['time']==recorded['time']-3 and app.env.snapshot()==recorded
        assert app.display['prediction']==app.env.recorder.get(app.replay_index)['prediction']
        app.go_live()
        assert app.display==recorded
        for _ in range(12): app.taskMgr.step()
        if captures:
            if Path('output/ai_predictive.png').exists():
                shutil.copyfile('output/ai_predictive.png',output/'before-m02.png')
            app.screenshot(output/'after-heatmap-inspector.png')
            app.toggle_inspector(); app.toggle_heatmap()
            for _ in range(3): app.taskMgr.step()
            app.screenshot(output/'after-wildfire.png')
            app.toggle_heatmap(); app.toggle_inspector()

        samples=[]; prediction_ms=[]; policy_ms=[]
        memory=[process.memory_info().rss/2**20]; active_sample_ticks=0
        for frame in range(frames):
            before=time.perf_counter()
            if frame%30==0:
                app.single_step()
                active_sample_ticks+=1
                if frame%300==0:
                    phase=frame//300
                    app.env.set_weather(35+phase%5*38, 2+phase%5, .19+phase%3*.09)
                    app.refresh_forecast()
                    app.show_snapshot(app.env.snapshot())
                if app.display['prediction_tick']==app.env.time and app.overlay_predictor:
                    prediction_ms.append(app.overlay_predictor.latency_ms)
                if app.env.ai and app.env.ai['tick']==app.env.time-1:
                    policy_ms.append(app.env.ai['inference_ms'])
            app.taskMgr.step()
            samples.append((time.perf_counter()-before)*1000)
            if frame%300==0:memory.append(process.memory_info().rss/2**20)
        memory.append(process.memory_info().rss/2**20)
        app.reset()
        assert app.env.time==0 and len(app.env.recorder)==1
        app.overview()
        row,col=17,19
        world=Point3(col,row,app.landscape.height(col,row))
        camera_point=app.cam.getRelativePoint(app.render,world)
        pointer=Point2()
        assert app.camLens.project(camera_point,pointer) and app.locate_cell(pointer)==(row,col)
        app.arm_ignition();app.inspect_cell((row,col))
        assert app.env.state.status[row,col]==1
        app.orbit.reset()
        app.toggle_presentation()
        assert app.presentation and app.dashboard.technical.isHidden()
        if app.inspector_visible:app.toggle_inspector()
        for _ in range(3):app.taskMgr.step()
        if captures:app.screenshot(output/'presentation.png')
        app.toggle_presentation()
        app.toggle_comparison()
        assert set(app.compared)==set(app.compare_modes)
        for _ in range(12):app.single_step()
        assert {env.time for env in app.compared.values()}=={12}
        assert all(np.array_equal(env.state.elevation,app.env.state.elevation) for env in app.compared.values())
        for mode in app.compared:
            app.view_compared(mode)
            assert app.display['mode']==mode and app.env.time==12
        app.view_compared('traditional')
        for _ in range(3):app.taskMgr.step()
        if captures:app.screenshot(output/'live-comparison.png')
        app.toggle_comparison()
        app.load_scenario(replace(initial,mode='traditional'))
        discharge=False
        for _ in range(65):
            app.single_step()
            discharge=any(u.get('discharge_tick')==app.env.time for u in app.display['units'])
            if discharge:break
        assert discharge
        app.focus(next(i for i,u in enumerate(app.display['units']) if u.get('discharge_tick')==app.env.time))
        app.toggle_routes()
        for _ in range(3):app.taskMgr.step()
        if captures:app.screenshot(output/'vehicle-response.png')
        app.toggle_benchmarks()
        assert app.benchmarks.root is not None
        for _ in range(3):app.taskMgr.step()
        if captures:app.screenshot(output/'benchmark-center.png')
        app.toggle_benchmarks()
        app.reset()
        assert app.env.time==0 and len(app.env.recorder)==1
        stats=dict(quality=quality,native=not offscreen,frames=frames,active_sample_ticks=active_sample_ticks,
                   fps=1000/float(np.mean(samples)),p50_frame_ms=float(np.median(samples)),
                   measured_seconds=float(np.sum(samples))/1000,
                   p95_frame_ms=float(np.percentile(samples,95)),p99_frame_ms=float(np.percentile(samples,99)),
                   startup_seconds=startup,process_rss_mib=memory,
                   prediction_p50_ms=float(np.median(prediction_ms)) if prediction_ms else None,
                   prepared_policy_p50_ms=float(np.median(policy_ms)) if policy_ms else None,
                   renderer=app.win.getGsg().getDriverRenderer(),
                   checks=['forecast and masking','actual PPO probabilities','historical replay isolation','projected terrain pick',
                           'ignition callback','repeated reset','presentation layout','paired controller switching',
                           'recorded water effect','benchmark view'])
        (output/f'graphics-{quality}.json').write_text(json.dumps(stats,indent=2))
        print(json.dumps(stats,indent=2))
    finally:
        app.destroy()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quality',choices=['low','medium','high'],default='medium')
    parser.add_argument('--frames',type=int,default=900)
    parser.add_argument('--offscreen',action='store_true')
    parser.add_argument('--captures',action='store_true')
    args=parser.parse_args()
    check(args.quality,args.frames,args.offscreen,args.captures)
