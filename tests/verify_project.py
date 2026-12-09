"""Read only validation of the archived project, independent of the optimizer."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'results/raw'
PROCESSED = ROOT / 'results/processed'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def notebook_digest(path):
    cells = load_json(path)['cells']
    sources = [(c['cell_type'], ''.join(c['source'])) for c in cells]
    return hashlib.sha256(json.dumps(sources, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def verify_entries(entries, base):
    for name, metadata in entries.items():
        path = base / name
        require(path.is_file(), f'Missing file: {path}')
        require(digest(path) == metadata['sha256'], f'Fingerprint mismatch: {path}')
        if 'rows' in metadata:
            with path.open(encoding='utf-8', newline='') as handle:
                rows = sum(1 for _ in csv.DictReader(handle))
            require(rows == metadata['rows'], f'Incorrect row count: {path}')
    return len(entries)


def verify_notebooks():
    import nbformat
    from IPython.core.inputtransformer2 import TransformerManager
    transformer = TransformerManager()
    notebooks = sorted((ROOT / 'notebooks').glob('*.ipynb'))
    require(len(notebooks) == 8, 'Expected eight notebooks')
    cells = code = 0
    for number, path in enumerate(notebooks, 1):
        require(path.name.startswith(f'{number:02d}_'), f'Unexpected notebook: {path}')
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        cells += len(notebook.cells)
        for cell in notebook.cells:
            if cell.cell_type == 'code':
                code += 1
                compile(transformer.transform_cell(cell.source), str(path), 'exec')
                require(cell.execution_count is not None, f'Unexecuted cell: {path}')
                require(not any(o.output_type == 'error' for o in cell.outputs),
                        f'Saved execution error: {path}')
    return len(notebooks), cells, code


def verify_manifests():
    m6 = load_json(RAW / 'nb06_pilot_manifest.json')
    m7 = load_json(RAW / 'nb07_experiment_manifest.json')
    m8 = load_json(PROCESSED / 'nb08_analysis_manifest.json')
    require(m7['schema_version'] == m8['schema_version'] == 2, 'Unexpected schema')
    source_hash = digest(ROOT / 'src/grover_maxcut.py')
    ensemble_hash = digest(RAW / 'maxcut_graph_ensemble.json')
    require(source_hash == m6['source_sha256'] == m7['source_sha256'] == m8['source_sha256'],
            'Shared module fingerprint mismatch')
    require(ensemble_hash == m7['ensemble_sha256'] == m8['ensemble_sha256'],
            'Ensemble fingerprint mismatch')
    require(digest(RAW / 'nb07_experiment_manifest.json') == m8['upstream_manifest_sha256'],
            'Notebook 08 does not reference the saved Notebook 07 manifest')
    for number, manifest in ((6, m6), (7, m7), (8, m8)):
        notebook = next((ROOT / 'notebooks').glob(f'{number:02d}_*.ipynb'))
        require(notebook_digest(notebook) == manifest['notebook_source_sha256'],
                f'Notebook {number:02d} source fingerprint mismatch')
    return (verify_entries(m6['files'], ROOT), verify_entries(m7['files'], ROOT),
            verify_entries(m8['files'], PROCESSED),
            verify_entries(m8['figures'], ROOT / 'results/figures'))


def verify_graphs():
    records = load_json(RAW / 'maxcut_graph_ensemble.json')['graphs']
    require(len(records) == 288, 'Unexpected ensemble size')
    require(Counter((g['n'], g['p']) for g in records) ==
            Counter({(n, p): 24 for n in (6, 8, 10, 12) for p in (0.25, 0.5, 0.75)}),
            'Incorrect graph strata')
    graphs, tables = {}, {}
    for g in records:
        gid = g['graph_id']
        require(gid not in graphs, f'Duplicate graph: {gid}')
        n, N = g['n'], g['N']
        require(N == 2 ** (n - 1), f'Incorrect search dimension: {gid}')
        edges = g['edges']
        require(len(edges) == g['m'] and len({(u, v) for u, v, w in edges}) == len(edges),
                f'Invalid edge count: {gid}')
        require(all(0 <= u < v < n and w == 1 for u, v, w in edges), f'Invalid edge: {gid}')
        # Index a corresponds to the full binary assignment a << 1.
        table = [sum(w * (((a << 1) >> u ^ (a << 1) >> v) & 1)
                     for u, v, w in edges) for a in range(N)]
        require(sorted(Counter(table).items()) == [tuple(h) for h in g['histogram']],
                f'Objective histogram mismatch: {gid}')
        require(max(table) == g['opt'] and table.count(g['opt']) == g['multiplicity'],
                f'Incorrect optimum or multiplicity: {gid}')
        graphs[gid], tables[gid] = g, table
    pilot = load_json(RAW / 'nb06_pilot_graphs.json')
    require(len(pilot) == 12 and len({g['graph_id'] for g in pilot}) == 12,
            'Incorrect pilot graph count')
    for g in pilot:
        reference = graphs[g['graph_id']]
        require(all(reference[k] == v for k, v in g.items()),
                f'Pilot input mismatch: {g["graph_id"]}')
    return graphs, tables, {g['graph_id'] for g in pilot}


def verify_trials(graphs, tables, pilot_ids):
    files = {
        'nb06_first_arrival_trials.csv': 2400,
        'nb06_bounded_trials.csv': 8640,
        'nb07_first_arrival_trials.csv': 28800,
        'nb07_bounded_trials.csv': 69120,
        'nb07_target_trials.csv': 11520,
        'nb07_replication_trials.csv': 28800,
        'nb07_common_heldout_trials.csv': 14400,
    }
    seeds = {'nb06': set(), 'nb07': set()}
    quantum = Counter()
    classical = 0
    for name, expected in files.items():
        phase = name[:4]
        identities = set()
        with (RAW / name).open(encoding='utf-8', newline='') as handle:
            for i, row in enumerate(csv.DictReader(handle), 1):
                gid = row['graph_id']
                g, table = graphs[gid], tables[gid]
                context = f'{name}, row {i}'
                if phase == 'nb06':
                    require(gid in pilot_ids, context)
                for key, graph_key in [('n', 'n'), ('N', 'N'), ('optimum', 'opt'),
                                       ('multiplicity', 'multiplicity')]:
                    if key in row:
                        require(int(row[key]) == g[graph_key], f'Graph metadata: {context}')
                if 'p' in row:
                    require(float(row['p']) == g['p'], f'Density metadata: {context}')
                index = int(row['index'])
                cut = int(row['cut'])
                require(0 <= index < len(table) and table[index] == cut,
                        f'Incorrect returned cut: {context}')
                p, v = int(row['phase_calls']), int(row['verification_calls'])
                logical, value = int(row['logical_queries']), int(row['value_queries'])
                require(min(p, v) >= 0 and logical == 1 + p + v and value == 1 + 2*p + v,
                        f'Incorrect oracle accounting: {context}')
                success = cut == g['opt']
                if 'success' in row:
                    require(row['success'].lower() in {'true', 'false', '1', '0'}, context)
                    require(success == (row['success'].lower() in {'true', '1'}),
                            f'Incorrect success flag: {context}')
                if 'quality' in row:
                    quality = cut / g['opt'] if g['opt'] else 1.0
                    require(math.isclose(float(row['quality']), quality, abs_tol=1e-12),
                            f'Incorrect solution quality: {context}')
                if 'budget' in row:
                    weight, budget = int(row['phase_weight']), int(row['budget'])
                    require(weight in (1, 2) and 1 + weight*p + v == budget,
                            f'Incorrect operational budget: {context}')
                    prefix = 'first_arrival_' if phase == 'nb06' else 'first_'
                    first_l, first_v = row[prefix+'logical'], row[prefix+'value']
                    require(bool(first_l) == bool(first_v) == success,
                            f'Incorrect first arrival metadata: {context}')
                    if success:
                        a, b = int(first_l), int(first_v)
                        require(1 <= a <= logical and a <= b <= value and
                                0 <= b-a <= p and 0 <= 2*a-b-1 <= v,
                                f'Invalid first arrival cost: {context}')
                else:
                    require(success, f'Diagnostic did not reach optimum: {context}')
                identity = (gid, row.get('phase_weight'), row.get('multiplier'),
                            row.get('target'), row['trial'])
                require(identity not in identities, f'Duplicate trial identity: {context}')
                identities.add(identity)
                for key in ('seed', 'quantum_seed', 'classical_seed'):
                    if key in row:
                        seed = int(row[key])
                        require(seed >= 0 and seed not in seeds[phase], f'Duplicate seed: {context}')
                        seeds[phase].add(seed)
                if 'classical_first' in row:
                    require(1 <= int(row['classical_first']) <= g['N']-g['multiplicity']+1,
                            f'Invalid classical first arrival: {context}')
                    classical += 1
                quantum[phase] += 1
        require(len(identities) == expected, f'Incorrect trial count: {name}')
    return quantum, classical, {k: len(v) for k, v in seeds.items()}


def main():
    notebooks, cells, code = verify_notebooks()
    print(f'Notebooks: {notebooks}; cells: {cells}; executed code cells: {code}')
    pilot, experiment, analysis, figures = verify_manifests()
    print(f'Fingerprints verified: {pilot} pilot files, {experiment} experiment CSVs, '
          f'{analysis} analysis CSVs, {figures} figures')
    graphs, tables, pilot_ids = verify_graphs()
    print(f'Graph objectives verified: {len(graphs)} graphs, '
          f'{sum(map(len, tables.values())):,} reduced candidates')
    quantum, classical, seeds = verify_trials(graphs, tables, pilot_ids)
    print(f'Pilot quantum trajectories: {quantum["nb06"]:,}; unique seeds: {seeds["nb06"]:,}')
    print(f'Main quantum trajectories: {quantum["nb07"]:,}; classical trajectories: {classical:,}; '
          f'unique main seeds: {seeds["nb07"]:,}')
    print('All archive integrity and semantic checks passed.')


if __name__ == '__main__':
    main()
