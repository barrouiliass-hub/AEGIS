"""Extended headless verification with live weather, ignitions and bounded memory."""
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import psutil
from aegis.config import Config
from aegis.simulation.environment import Environment
from aegis.evaluation.metrics import measure


def run(mode,steps=2000):
    env=Environment(Config(seed=42,mode=mode))
    memory=[]
    started=time.perf_counter()
    for i in range(steps):
        if i%100==0:
            env.set_weather((i*13)%360,2+(i//100)%6,.22)
            for row in (12,18,24,30):
                env.ignite((row,14+(i//100)%5))
        env.step()
        if i in (299,999,1999):
            memory.append({'step':i+1,'rss_mb':psutil.Process().memory_info().rss/1024**2,
                           'history_bytes':env.recorder.bytes_used})
    elapsed=time.perf_counter()-started
    assert len(env.recorder)==300
    assert not any(k.startswith(('panda3d','direct.')) for k in sys.modules)
    return {'mode':mode,'seed':42,'steps':steps,'seconds':elapsed,'steps_per_second':steps/elapsed,
            'memory_samples':memory,'metrics':measure(env),'config':env.config.as_dict()}


if __name__=='__main__':
    results=[run('none'),run('traditional')]
    Path('output').mkdir(exist_ok=True)
    Path('output/extended_headless.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
