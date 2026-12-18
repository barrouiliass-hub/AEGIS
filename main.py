"""AEGIS entry point. Headless mode never imports Panda3D."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
from aegis.config import BASE_MODES, FINAL_MODES, FLEET_MODES, Config
from aegis.simulation.presets import PRESETS, configure_preset
from aegis.simulation.environment import Environment


def main():
    parser=argparse.ArgumentParser(description='AEGIS local wildfire command center')
    parser.add_argument('--config',default=str(Path(__file__).parent/'config/simulation.yaml'))
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--steps',type=int,default=200)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--mode',choices=(*BASE_MODES,*FINAL_MODES,*FLEET_MODES))
    parser.add_argument('--recommended-v4',action='store_true')
    parser.add_argument('--preset',choices=PRESETS)
    parser.add_argument('--presentation',action='store_true',help='Open in the classroom presentation layout')
    parser.add_argument('--size',type=int)
    parser.add_argument('--quality',choices=['low','medium','high'],default='medium')
    parser.add_argument('--graphics-check',action='store_true')
    parser.add_argument('--onscreen',action='store_true',help='Use a real window for graphics-check')
    parser.add_argument('--frames',type=int,default=180)
    parser.add_argument('--record',help='Save bounded history to a .aegis file')
    parser.add_argument('--replay',help='Open a saved .aegis history for graphical inspection')
    parser.add_argument('--output',help='Write headless measurement JSON')
    args=parser.parse_args()
    if args.steps<0 or args.frames<1:
        parser.error('steps must be nonnegative and frames positive')
    config=Config.load(args.config)
    if args.recommended_v4 and args.mode is None:
        selection=Path(__file__).parent/'experiments/m04b/frozen-selection.json'
        if not selection.is_file():parser.error('The validated 04B selection is missing')
        args.mode=json.loads(selection.read_text(encoding='utf-8'))['recommended']
    if args.preset:
        config=configure_preset(config,args.preset)
    config=replace(config,**{k:getattr(args,k) for k in ('seed','mode','size') if getattr(args,k) is not None})
    if args.headless:
        start=time.perf_counter()
        env=Environment(config)
        startup=time.perf_counter()-start
        before=time.perf_counter()
        metrics=env.snapshot()['metrics']
        for _ in range(args.steps):
            metrics=env.step()
        elapsed=time.perf_counter()-before
        import sys
        assert not any(k.startswith(('panda3d','direct.')) for k in sys.modules)
        result={'config':config.as_dict(),'metrics':metrics,'steps':args.steps,'elapsed_seconds':elapsed,
                'steps_per_second':args.steps/max(elapsed,1e-9),'startup_seconds':startup,
                'recording_bytes':env.recorder.bytes_used,'graphics_imported':False}
        try:
            import psutil
            result['rss_mb']=psutil.Process().memory_info().rss/1024**2
        except ImportError:
            result['rss_mb']=None
        if args.record:
            Path(args.record).parent.mkdir(parents=True,exist_ok=True)
            env.recorder.save(args.record,config.as_dict())
        if args.output:
            Path(args.output).parent.mkdir(parents=True,exist_ok=True)
            Path(args.output).write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2))
    else:
        from aegis.visualization.application import Application, graphics_check
        if args.graphics_check:
            graphics_check(config,args.quality,args.frames,args.onscreen)
        else:
            if args.replay:
                from aegis.timeline.replay import load
                metadata,recorder=load(args.replay)
                config=Config(**metadata)
            app=Application(config,args.quality)
            if args.presentation:
                app.toggle_presentation()
            if args.replay:
                app.open_recording(recorder)
            app.run()


if __name__=='__main__':
    main()
