"""Local artifact IO. All CLI output is placed beneath an ignored outputs directory."""
import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def new_output(path):
    path = Path(path).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise ValueError(f'Output path is not a directory: {path}')
    if path.exists() and any(path.iterdir()):
        raise ValueError(f'Output directory is not empty: {path}. Choose a new directory to preserve prior runs.')
    path.mkdir(parents=True, exist_ok=True)
    (path / '.gitignore').write_text('*\n')
    return path


def patient_files(path, suffix='record'):
    paths = sorted(Path(path).glob(f'patient_*.{suffix}.json'))
    if not paths:
        raise ValueError(f'No patient {suffix} files found in {path}')
    return paths
