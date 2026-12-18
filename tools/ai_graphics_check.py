"""Native/offscreen AI integration evidence, actual inference and detached replay."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import psutil
from aegis.config import BASE_MODES, FINAL_MODES, FLEET_MODES, Config
from aegis.visualization.application import Application

parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['traditional','dqn','predictive'],default='predictive')
parser.add_argument('--frames',type=int,default=600);parser.add_argument('--onscreen',action='store_true')
args=parser.parse_args();Path('output').mkdir(exist_ok=True)
start=time.perf_counter();app=Application(Config(mode=args.mode),offscreen=not args.onscreen,benchmark=True)
startup=time.perf_counter()-start
for pos in ((15,13),(16,14),(17,15),(18,16),(19,17)):app.env.ignite(pos)
app.toggle_heatmap();app.inspector_visible=args.mode!='traditional'
for _ in range(12):app.single_step()
assert app.display['prediction'] is not None
if args.mode!='traditional':assert app.display['ai']['controller']==args.mode
for _ in range(30):app.taskMgr.step()
app.screenshot(f'output/ai_{args.mode}.png')
before=app.env.snapshot();app.replay_move(-3)
assert app.env.snapshot()==before
historical=app.display
assert historical['time']<before['time']
assert historical.get('prediction')==app.env.recorder.get(app.replay_index).get('prediction')
app.go_live();assert app.env.snapshot()==before
samples=[];memory=psutil.Process().memory_info().rss/2**20
for i in range(args.frames):
    start=time.perf_counter()
    if i%30==0:app.single_step()
    app.taskMgr.step();samples.append(time.perf_counter()-start)
result={'mode':args.mode,'frames':args.frames,'onscreen':args.onscreen,'startup_seconds':startup,
        'fps':args.frames/sum(samples),'p95_frame_ms':float(np.percentile(samples,95)*1000),
        'rss_before_mb':memory,'rss_after_mb':psutil.Process().memory_info().rss/2**20,
        'time':app.env.time,'heatmap':True,'replay_isolation':True,'renderer':app.win.getGsg().getDriverRenderer(),
        'policy_ms':app.env.ai.get('inference_ms'),'prediction_ms':app.overlay_predictor.latency_ms}
app.toggle_heatmap();assert not app.heatmap_visible
app.reset();assert app.env.time==0 and not app.env.ai
result['reset']=True
seen={app.env.config.mode}
for _ in range(len(BASE_MODES)+len(FINAL_MODES)+len(FLEET_MODES)):
    app.switch_mode();seen.add(app.env.config.mode)
assert seen==set((*BASE_MODES,*FINAL_MODES,*FLEET_MODES))
result['mode_switches']=sorted(seen)
app.destroy();Path(f'output/ai_graphics_{args.mode}.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
