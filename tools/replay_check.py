"""Exercise the actual CLI saved-history branch with a bounded native run."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from aegis.visualization.application import Application
from main import main


def bounded_run(self):
    assert self.loaded_replay and self.display['time']==200 and self.env.time==0
    self.replay_move(-1)
    assert self.display['time']==199 and self.env.time==0
    for _ in range(5):self.taskMgr.step()
    self.screenshot('output/replay_view.png')
    self.go_live()
    assert not self.loaded_replay and self.display['time']==0 and len(self.env.recorder)==1
    self.single_step()
    assert self.env.time==1 and self.env.recorder.get(-1)['time']==1
    assert self.env.recorder.get(0)['time']==0
    self.destroy()
    print('PASS: saved replay CLI, historical inspection, independent live restart and recording order')


Application.run=bounded_run
sys.argv=['main.py','--replay','output/cli_test.aegis','--quality','low']
main()
