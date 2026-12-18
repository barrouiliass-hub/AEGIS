"""Package AEGIS 2 and verify it from a clean extraction."""
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / 'output/AEGIS_2_submission.zip'
PREFIX = 'AEGIS_2/'
FOLDERS = ('aegis', 'config', 'data', 'docs', 'experiments', 'learning_examples',
           'models', 'tests', 'tools', 'output/m03', 'output/m04b')
PLAIN = ('README.md', 'AGENTS.md', 'main.py', 'lab.py', 'pyproject.toml', '.gitignore',
         'requirements.txt', 'requirements.lock.txt', 'RUN_AEGIS_2.bat', 'RUN_AEGIS.bat',
         'RUN_TESTS.bat', 'Launch AEGIS.cmd', 'output/m04b-final.xml', 'output/m04b-launcher.json')
REQUIRED = {
    'aegis/visualization/strategy_explorer.py', 'models/m04b/deployment.json',
    'models/m03/deployment.json', 'models/prediction/deployed.joblib',
    'experiments/m04a/forecast-metrics.json', 'experiments/m04b/final.json',
    'experiments/m04b/frozen-selection.json', 'experiments/m04b/execution-audit.json',
    'experiments/m04b/demonstrations.npz', 'experiments/m04b/expert-trajectories.jsonl',
    'experiments/m04b/index.html', 'output/m04b/strategy-explorer.png',
    'output/m04b/decisions.json', 'docs/AEGIS_2_FINAL_REPORT.md', 'docs/DECISION_WALKTHROUGH.md',
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def files_to_package():
    paths = set(PLAIN)
    for folder in FOLDERS:
        for path in (ROOT / folder).rglob('*'):
            relative = path.relative_to(ROOT)
            if not path.is_file() or {'__pycache__', '.pytest_cache'} & set(relative.parts):
                continue
            if path.suffix in ('.pyc', '.pkl', '.log', '.tmp') or path.name.endswith('.partial'):
                continue
            if relative.as_posix() == 'data/wildfire.npz':
                continue
            paths.add(relative.as_posix())
    missing = {name for name in paths | REQUIRED if not (ROOT / name).is_file()} | (REQUIRED - paths)
    if missing:
        raise FileNotFoundError(f'Missing submission files: {sorted(missing)}')
    return sorted(paths)


class BenchmarkLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ('href', 'src') and value and not value.startswith('#'):
                self.paths.add(value)


def verify_extraction(archive, manifest, destination):
    archive.extractall(destination)
    root = Path(destination) / 'AEGIS_2'
    for item in manifest:
        if digest((root / item['path']).read_bytes()) != item['sha256']:
            raise ValueError(f'Extracted SHA-256 mismatch: {item["path"]}')
    center = root / 'experiments/m04b/index.html'
    links = BenchmarkLinks()
    links.feed(center.read_text(encoding='utf-8'))
    for link in sorted(links.paths):
        if not (center.parent / link).is_file():
            raise FileNotFoundError(f'Unresolved offline benchmark link: {link}')

    start_flags = (('--recommended-v4',), ('--mode', 'planner_v4'), ('--mode', 'hybrid_v4'),
                   ('--mode', 'standard_v3'), ('--mode', 'predictive_v3'))
    start_modes = ('traditional', 'planner_v4', 'hybrid_v4', 'standard_v3', 'predictive_v3')
    runs = []
    for flags, mode in zip(start_flags, start_modes):
        command = ['main.py', '--headless', '--preset', 'multiple', '--steps', '8', *flags]
        result = subprocess.run([sys.executable, *command], cwd=root, capture_output=True,
                                text=True, encoding='utf-8', timeout=90, check=False)
        if result.returncode:
            raise RuntimeError(f'Clean startup failed for {mode}: {result.stderr}\n{result.stdout}')
        summary = json.loads(result.stdout)
        if (summary['config']['mode'], summary['steps'], summary['graphics_imported']) != (mode, 8, False):
            raise ValueError(f'Unexpected clean startup result for {mode}: {summary}')
        runs.append({'command': command, 'result': summary})
    return {'offline_links': sorted(links.paths), 'clean_headless': runs}


def package():
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    temporary = DESTINATION.with_suffix('.partial.zip')
    original = DESTINATION.with_name('AEGIS_submission.zip')
    original_before = digest(original.read_bytes()) if original.exists() else None
    manifest = []
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        for relative in files_to_package():
            payload = (ROOT / relative).read_bytes()
            manifest.append({'path': relative, 'bytes': len(payload), 'sha256': digest(payload)})
            archive.writestr(PREFIX + relative, payload)
        archive.writestr(PREFIX + 'SUBMISSION_MANIFEST.json', json.dumps({'files': manifest}, indent=2))
    with zipfile.ZipFile(temporary) as archive, tempfile.TemporaryDirectory(prefix='aegis_2_clean_') as extraction:
        if archive.testzip() is not None:
            raise OSError('Submission ZIP CRC validation failed')
        verification = verify_extraction(archive, manifest, extraction)
    original_after = digest(original.read_bytes()) if original.exists() else None
    if original_before != original_after:
        raise RuntimeError('The historical AEGIS archive changed during packaging')
    temporary.replace(DESTINATION)
    verified = {'archive': DESTINATION.name, 'files': len(manifest), 'bytes': DESTINATION.stat().st_size,
                'sha256': digest(DESTINATION.read_bytes()), 'original_sha256': original_after,
                'crc_verified': True, 'all_extracted_digests_verified': True, **verification}
    DESTINATION.with_name('AEGIS_2_submission_verification.json').write_text(
        json.dumps(verified, indent=2), encoding='utf-8')
    print(f'{DESTINATION} ({verified["files"]} verified files, {verified["bytes"]:,} bytes)')
    print('Clean extraction verified:', ', '.join(r['result']['config']['mode'] for r in verification['clean_headless']))


if __name__ == '__main__':
    package()
