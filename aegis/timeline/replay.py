import json
import zlib
from pathlib import Path
from .recorder import Recorder


def load(path):
    data = json.loads(zlib.decompress(Path(path).read_bytes()))
    if data.get('schema') != 1 or not data.get('frames'):
        raise ValueError('Unsupported or empty recording')
    recorder = Recorder(max(2, len(data['frames'])))
    for frame in data['frames']:
        recorder.record(frame)
    return data['metadata'], recorder
