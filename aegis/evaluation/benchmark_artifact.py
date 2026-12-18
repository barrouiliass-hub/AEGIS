"""Load and check the saved final experiment before showing it in the app."""
import json
import math
from pathlib import Path


def load_benchmark(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    required = ('none','traditional','random_all','random_feasible','standard','predictive')
    for strategy in required:
        result = data['summary'][strategy]
        value = result['preservation']['mean']
        if result['episodes'] <= 0 or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'Invalid benchmark summary for {strategy}')
    paired = data['paired_predictive_minus_standard']
    if (len(paired['interval_95']) != 2 or not all(math.isfinite(v) for v in paired['interval_95'])
            or not math.isfinite(paired['mean'])):
        raise ValueError('Invalid paired difference')
    return data
