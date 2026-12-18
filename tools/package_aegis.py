"""Build the offline project archive without virtual environments or large scratch data."""
import hashlib
import json
from pathlib import Path
import zipfile


def package():
    root=Path(__file__).resolve().parents[1]
    destination=root/'output'/'AEGIS_submission.zip'
    temporary=destination.with_suffix('.partial.zip')
    folders=('aegis','config','docs','tests','tools','models','data','experiments','output/m03')
    plain=('README.md','AGENTS.md','RUN_AEGIS.bat','RUN_TESTS.bat','Launch AEGIS.cmd','main.py','lab.py',
           'requirements.txt','requirements.lock.txt','pyproject.toml','.gitignore')
    paths={root/name for name in plain}
    for folder in folders:
        for path in (root/folder).rglob('*'):
            if not path.is_file():continue
            parts=path.relative_to(root).parts
            if '__pycache__' in parts or path.suffix in ('.pyc','.tmp','.pkl','.npz','.log'):
                continue
            if parts[:3]==('experiments','m03','candidates') and len(parts)>4 and not (root.joinpath(*parts[:4])/'training.json').exists():
                continue
            if path.name.startswith('pre-optimization-'):continue
            paths.add(path)
    for name in ('m03-regression.xml','m03-final.xml','milestone03_baseline.xml','milestone02_tests.xml','ai_predictive.png'):
        path=root/'output'/name
        if path.exists():paths.add(path)
    required={'models/m03/deployment.json','models/prediction/deployed.joblib',
              'experiments/m03/final_benchmark.json','experiments/m03/index.html','docs/FINAL_PROJECT_REPORT.md',
              'output/m03/after-heatmap-inspector.png','output/m03/presentation.png','output/m03/benchmark-center.png',
              'output/m03/live-comparison.png','output/m03/vehicle-response.png','output/m03/after-wildfire.png','output/m03-final.xml'}
    member_names={path.relative_to(root).as_posix() for path in paths}
    if required-member_names:raise FileNotFoundError(f'Missing submission artifacts: {required-member_names}')
    manifest=[]
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        for path in sorted(paths):
            relative=path.relative_to(root).as_posix()
            data=path.read_bytes()
            manifest.append({'path':relative,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
            archive.writestr(f'AEGIS/{relative}',data)
        archive.writestr('AEGIS/SUBMISSION_MANIFEST.json',json.dumps({'files':manifest},indent=2))
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:raise OSError('Submission ZIP integrity check failed')
        assert all(f'AEGIS/{name}' in archive.namelist() for name in required)
    temporary.replace(destination)
    print(destination, len(manifest), 'verified files', destination.stat().st_size, 'bytes')


if __name__=='__main__':
    package()
