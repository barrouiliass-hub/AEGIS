from collections import deque
import json
import zlib


class Recorder:
    def __init__(self, limit=300):
        self.frames = deque(maxlen=limit)

    def record(self, snapshot):
        self.frames.append(zlib.compress(json.dumps(snapshot, separators=(',', ':')).encode(), 3))

    def get(self, index):
        return json.loads(zlib.decompress(self.frames[index]))

    def replace_latest(self, snapshot):
        """Update the current recorded frame after same-tick GUI commands or inference."""
        if self.frames and self.get(-1)['time'] == snapshot['time']:
            self.frames[-1] = zlib.compress(json.dumps(snapshot, separators=(',', ':')).encode(), 3)

    def __len__(self):
        return len(self.frames)

    @property
    def bytes_used(self):
        return sum(map(len, self.frames))

    def save(self, path, metadata):
        payload = {'schema': 1, 'metadata': metadata, 'frames': [self.get(i) for i in range(len(self))]}
        from pathlib import Path
        Path(path).write_bytes(zlib.compress(json.dumps(payload).encode(), 6))
