"""Run a native AEGIS 2.0 smoke/benchmark and record decisions shown in the app."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time

START=time.perf_counter()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import psutil
from aegis.config import Config
from aegis.prediction.horizons import ForecastFamily
from aegis.prediction.features import NAMES, extract
from aegis.simulation.presets import configure_preset
from aegis.visualization.application import Application
from tools.m04_benchmark import save_json

OUT=Path('output/m04b')


def forecast_example(env, family):
    horizon=15
    values=family.predict(env,horizon)
    row,col=map(int,np.unravel_index(values.argmax(),values.shape))
    model,name,_=family.artifacts[horizon]
    x=extract(env.state,env.weather)[row*env.state.size+col:row*env.state.size+col+1]
    z=float(model.decision_function(x)[0])
    return dict(cell=[row,col],horizon=horizon,model=name,z=z,probability=float(values[row,col]),
                sigmoid=1/(1+math.exp(-z)),features={key:float(x[0,NAMES.index(key)]) for key in ('fuel','moisture','density','fire_distance')})


def capture_decisions(app,mode,family,count):
    config=replace(app.env.config,mode=mode)
    app.load_scenario(config)
    traces=[]
    for i in range(count):
        if i==3:
            app.dashboard.sliders['direction']['value']=140
            app.dashboard.sliders['wind_speed']['value']=7
            app.dashboard.sliders['moisture']['value']=.15
            app.weather_changed()
            did_ignite=app.env.ignite((16,21))
        else:
            did_ignite=False
        prior=app.env.snapshot()
        calculated=forecast_example(app.env,family)
        for _ in range(6):app.single_step()
        after=app.env.snapshot()
        assert after['strategy']['tick']==prior['time']
        traces.append(dict(mode=mode,tick=prior['time'],seed=prior['seed'],prior=prior['metrics'],weather=prior['weather'],
                           introduced_ignition=did_ignite,prior_units=prior['units'],forecast=calculated,
                           decision=after['strategy'],observed=after['metrics'],observed_units=after['units'],
                           observed_tick=after['time']))
    return traces


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames',type=int,default=1500)
    parser.add_argument('--offscreen',action='store_true')
    parser.add_argument('--quality',choices=('low','medium','high'),default='medium')
    parser.add_argument('--frames-per-tick',type=int,default=20)
    parser.add_argument('--timing-only',action='store_true',help='Measure the planner without replacing previously captured evidence')
    args=parser.parse_args()
    if args.frames<1 or args.frames_per_tick<1:
        parser.error('frames and frames per tick must be positive')
    OUT.mkdir(parents=True,exist_ok=True)
    config=configure_preset(Config(mode='planner_v4'),'multiple')
    app=Application(config,quality=args.quality,offscreen=args.offscreen,benchmark=True)
    startup=time.perf_counter()-START
    process=psutil.Process()
    if args.timing_only:
        try:
            path=OUT/f'{"offscreen" if args.offscreen else "native"}-timing-{args.quality}-{args.frames_per_tick}.json'
            measure(app,args,process,startup,0,path)
        finally:
            app.destroy()
        return
    try:
        family=ForecastFamily()
        traces=capture_decisions(app,'planner_v4',family,8)
        app.toggle_heatmap()
        assert app.display['prediction_meta']['horizon']==5
        app.next_horizon()
        assert app.display['prediction_meta']['horizon']==15
        app.next_horizon()
        assert app.display['prediction_meta']['horizon']==30
        app.toggle_routes()
        app.toggle_sectors()
        for _ in range(10):app.taskMgr.step()
        app.screenshot(OUT/'forecast-and-fleet.png')
        app.explorer_toggle()
        for _ in range(8):app.taskMgr.step()
        assert 'draws' in app.explorer.rows[app.display['strategy']['selected']]['text']
        app.screenshot(OUT/'strategy-explorer.png')
        app.explorer_toggle()
        app.single_step();app.single_step()
        live=app.env.snapshot()
        app.replay_move(-2)
        assert app.display['time']<live['time'] and app.env.snapshot()==live
        before=app.display.copy(); app.next_horizon()
        assert app.display==before and app.env.snapshot()==live
        app.go_live()
        hybrid_traces=capture_decisions(app,'hybrid_v4',family,6)
        traces+=hybrid_traces
        inspection=max(hybrid_traces,key=lambda item:sum('policy_probability' in c for c in item['decision']['candidates']))
        proposed_tick=inspection['observed_tick']
        if proposed_tick<app.env.time:
            app.replay_move(proposed_tick-app.env.time)
        app.explorer_toggle()
        for _ in range(8):app.taskMgr.step()
        selected=app.display['strategy']['selected']
        assert app.display['strategy']['candidates'][selected]['policy_probability']>=0
        assert 'Learned action probability' in app.explorer.rows[selected]['text']
        app.screenshot(OUT/'hybrid-explorer.png')
        app.explorer_toggle()
        app.go_live()
        app.toggle_comparison()
        assert len(app.compared)==3 and 'standard_v3' in app.compared and 'traditional' in app.compared
        for _ in range(8):app.single_step()
        assert {env.time for env in app.compared.values()}=={8}
        assert all(np.array_equal(env.state.elevation,app.env.state.elevation) for env in app.compared.values())
        app.dashboard.sliders['wind_speed']['value']=8
        app.weather_changed()
        assert all(env.weather.speed==8 for env in app.compared.values())
        for mode in app.compared:
            app.view_compared(mode)
            assert app.display['time']==8 and app.display['mode']==mode
        for _ in range(8):app.taskMgr.step()
        app.screenshot(OUT/'paired-live.png')
        app.toggle_comparison()
        app.toggle_benchmarks()
        assert app.benchmarks.root
        for _ in range(8):app.taskMgr.step()
        app.screenshot(OUT/'benchmark-center.png')
        app.toggle_benchmarks()
        app.toggle_routes();app.toggle_sectors()
        app.load_scenario(config)
        measure(app,args,process,startup,len(traces),OUT/'native.json')
        save_json(OUT/'decisions.json',traces)
    finally:
        app.destroy()


def measure(app,args,process,startup,trace_decisions,path):
    durations=[];rss=[];latencies=[]
    for frame in range(args.frames):
        started=time.perf_counter()
        if frame%args.frames_per_tick==0:
            app.single_step()
            record=app.env.strategy
            if record['tick']==app.env.time-1:
                latencies.append(record['latency_ms'])
        app.taskMgr.step()
        durations.append(time.perf_counter()-started)
        if frame%150==0:
            rss.append(process.memory_info().rss/2**20)
    metrics=dict(native=not args.offscreen,renderer=app.win.getGsg().getDriverRenderer(),startup_seconds=startup,
                 quality=args.quality,frames_per_tick=args.frames_per_tick,frames=args.frames,
                 elapsed_seconds=sum(durations),fps=args.frames/sum(durations),
                 frame_p95_ms=float(np.percentile(durations,95)*1000),frame_p99_ms=float(np.percentile(durations,99)*1000),
                 planner_p50_ms=float(np.median(latencies)),planner_p95_ms=float(np.percentile(latencies,95)),
                 rss_mib=rss,ticks=app.env.time,trace_decisions=trace_decisions,
                 comparisons=list(app.compare_modes) if trace_decisions else [])
    save_json(path,metrics)
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':main()
