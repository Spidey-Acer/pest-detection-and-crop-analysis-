"""Run the notebook's data cells against the local collection, without training."""
import json
from hashlib import sha256
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
cells = json.loads((ROOT / 'plant-leaf-diseases.ipynb').read_text('utf-8'))['cells']
source = {c['id']: ''.join(c['source']) for c in cells}


@pytest.fixture(scope='module')
def notebook():
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(ROOT)
        scope = {'display': lambda x: None}
        for key in ['setup', 'inventory', 'groups']:
            exec(source[key], scope)
        yield scope


def test_each_file_once(notebook):
    df = notebook['photos']
    files = {p for folder in Path('data/color').iterdir() if folder.is_dir()
             for p in folder.iterdir() if p.suffix.casefold() in {'.jpg', '.jpeg', '.png'}}
    assert len(files) == len(df) == df.path.nunique()
    assert files == set(df.path)
    for row in df.itertuples():
        assert row.label == row.path.parent.name
        assert row.sha == sha256(row.path.read_bytes()).hexdigest()


def test_whole_groups(notebook):
    df = notebook['photos']
    assert set(df.part) == {'train', 'validation', 'test'}
    assert df.groupby('label').part.nunique().min() == 3
    assert df.group.notna().all() and df.leaf.notna().any()
    for key in ['group', 'leaf', 'sha']:
        assert df.groupby(key).part.nunique().max() == 1
    # A missing ID can link two named leaves transitively through a near copy.
    sample = df.iloc[:6].copy().reset_index(drop=True)
    sample['label'] = 'crop'
    sample['path'] = [Path(f'{i}___photo{i}.jpg') for i in range(6)]
    sample['sha'] = list('abccef')
    sample['bits'] = [i.to_bytes(8, 'big') for i in [0, 7, 255, 65535, 2**32-1, 2**64-1]]
    notebook['split_photos'](sample, {'photo1':['crop:::x'], 'photo2':['crop:::x']})
    assert sample.group.nunique() == 3
    assert sample.group.iloc[:4].nunique() == 1


def test_corner_strips_hides_middle():
    scope = {}
    exec(source['setup'], scope)
    np = scope['np']
    images = np.random.default_rng(12).integers(0, 256, (2, 128, 128, 3), dtype=np.uint8)
    original = images.copy()
    y, x = np.indices((128, 128))
    dx, dy = np.minimum(x, 127-x), np.minimum(y, 127-y)
    visible = (np.minimum(dx, dy) < 4) & (np.maximum(dx, dy) < 24)
    masked = scope['corner_strips'](images)
    np.testing.assert_array_equal(images, original)
    np.testing.assert_array_equal(masked, np.where(visible[None, :, :, None], original, 128))


def test_validation_selects_penalty():
    import ast
    import numpy as np

    # Deliberately put the validation winner away from both endpoints.
    class Head:
        def __init__(self, alpha, solver):
            self.alpha = alpha

        def fit(self, data, target):
            np.testing.assert_array_equal(data[:, 0], [0, 3])
            np.testing.assert_array_equal(target, [0, 1])
            return self

        def predict(self, data):
            np.testing.assert_array_equal(data[:, 0], [1, 4])
            return [1, 0] if self.alpha == 1 else [0, 1]

    from sklearn.metrics import f1_score
    scope = dict(np=np, RidgeClassifier=Head, f1_score=f1_score,
                 y=np.array([0, 1, 0, 1, 0, 1]), train=np.array([0, 3]),
                 valid=np.array([1, 4]), test=np.array([2, 5]))
    tree = ast.parse(source['fit'])
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(tree, '<fit>', 'exec'), scope)
    assert scope['choose'](np.arange(6)[:, None]).alpha == 1



def test_only_drawn_chart_in_outputs_and_figures(tmp_path, monkeypatch):
    """Rebuild the chart from counts and geometry, without a photo input."""
    import ast
    import matplotlib
    matplotlib.use("Agg")
    import base64
    import re
    import numpy as np
    import pandas as pd
    from PIL import Image

    pngs = []
    for cell in cells:
        assert not cell.get('attachments')
        for output in cell.get('outputs', []):
            data = output.get('data', {})
            assert set(data) <= {'text/plain', 'text/html', 'image/png'}
            html = ''.join(data.get('text/html', [])).lower()
            assert not re.search(r'<(img|svg|canvas|object|iframe)|url\s*\(|data:image', html)
            if 'image/png' in data:
                assert cell is cells[11]
                pngs.append(base64.b64decode(data['image/png']))
    chart = ROOT / 'figures' / 'accuracy.png'
    assert list(chart.parent.rglob('*')) == [chart]
    assert pngs == [chart.read_bytes()]

    summary = ''.join(''.join(o.get('text', [])) for o in cells[10]['outputs'])
    counts = ast.literal_eval(re.search(r'Correct: (.+)', summary)[1])
    total = int(re.search(r'Test photos: (\d+)', summary)[1])
    scope = {'display': lambda value: None}
    monkeypatch.chdir(tmp_path)
    exec(source['setup'], scope)
    scope['visible'] = scope['corner_strips'](np.zeros((1,128,128,1)))[0,:,:,0] == 0
    scope['results'] = pd.DataFrame({'Accuracy': pd.Series(counts) / total})
    exec(''.join(cells[11]['source']), scope)
    assert all(not ax.images for ax in scope['fig'].axes)
    with Image.open(chart) as saved, Image.open('figures/accuracy.png') as rebuilt:
        np.testing.assert_array_equal(saved, rebuilt)
