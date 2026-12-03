"""Find and read batches: the folders evals.run writes (manifest.json, runs.jsonl, results.jsonl).

Name a batch by its folder, or by its label or a unique part of its folder name, for example
r1-baseline or r4b. Names are looked up in this project's evals/results/ and in the course
recordings (the package's recordings/ folder). Nothing here changes a batch: recordings are evidence.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT / 'evals' / 'results'


def recordings_dir() -> Path | None:
    """The package's recordings/ folder, found from the .module8-root marker (None outside the package)."""
    for folder in (PROJECT, *PROJECT.parents):
        if (folder / '.module8-root').is_file():
            return folder / 'recordings'
    return None


def find_batch(name: str | Path, places: list[Path] | None = None, kind: str = 'run') -> Path:
    """The folder of one batch of this kind ('run': evals.run; 'judge': evals.judge). A label that
    matches exactly wins over a partial match. If a label names several batches, a folder named after
    the label wins (a renamed folder keeps its old label inside); among the rest (a batch rescored twice,
    say), the newest is used and the choice printed."""
    path = Path(name)
    if (path / 'manifest.json').is_file():
        return path
    places = places if places is not None else [RESULTS_DIR, recordings_dir()]
    manifests = {f: _manifest(f) for place in places if place and place.is_dir() for f in sorted(place.iterdir())
                 if (f / 'manifest.json').is_file()}
    folders = [f for f, m in manifests.items() if m.get('kind', 'run') == kind]
    exact = [f for f in folders if manifests[f].get('label') == str(name)]
    exact = [f for f in exact if f.name.endswith(f'-{name}')] or exact
    matches = exact or [f for f in folders if str(name) in f.name]
    if not matches:
        raise SystemExit(f'No {kind} batch matches {str(name)!r} in evals/results/ or the recordings.')
    if len(matches) > 1 and not exact:
        raise SystemExit(f'{str(name)!r} matches several batches: {", ".join(m.name for m in matches)}. '
                         'Use more of the name.')
    if len(matches) > 1:
        print(f'{name}: {len(matches)} batches have this label; using the newest, {matches[-1].name}')
    return matches[-1]


def _manifest(folder: Path) -> dict:
    return json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


@dataclass
class Batch:
    """One batch, read from its folder: what ran (manifest), each run's record, each run's checks."""

    folder: Path
    manifest: dict
    results: list[dict]
    _runs: dict | None = field(default=None, repr=False)

    @property
    def label(self) -> str:
        return self.manifest.get('label') or self.folder.name

    @property
    def runs(self) -> dict[str, dict]:
        """Run records by run_id (read on first use: runs.jsonl is the large file)."""
        if self._runs is None:
            self._runs = {r['run_id']: r for r in read_jsonl(self.folder / 'runs.jsonl')}
        return self._runs


def load_batch(name: str | Path) -> Batch:
    folder = find_batch(name)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    return Batch(folder, manifest, read_jsonl(folder / 'results.jsonl'))
