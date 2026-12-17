"""Validate every trial, aggregate results, and draw report figures."""
from pathlib import Path
from collections import defaultdict
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
METHODS = ['ORB', 'SuperPoint']
COLORS = {'ORB': '#cf6c22', 'SuperPoint': '#176aa5'}


def load_rows():
    with (RESULTS / 'raw_results.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in row:
            if key not in ['scene', 'condition', 'method']:
                row[key] = float(row[key])
    return rows


def aggregate(rows):
    return {'n': len(rows),
            'precision_pct': float(np.mean([r['precision'] for r in rows]) * 100),
            'correct_mean': float(np.mean([r['n_correct'] for r in rows])),
            'matches_mean': float(np.mean([r['n_matches'] for r in rows])),
            'success3_pct': float(np.mean([r['success_3px'] for r in rows]) * 100),
            'success5_pct': float(np.mean([r['success_5px'] for r in rows]) * 100),
            'success10_pct': float(np.mean([r['success_10px'] for r in rows]) * 100),
            'pair_ms_mean': float(np.mean([r['total_ms'] for r in rows])),
            'n_ref_mean': float(np.mean([r['n_ref'] for r in rows])),
            'n_target_mean': float(np.mean([r['n_target'] for r in rows])),
            'pooled_precision_pct': float(sum(r['n_correct'] for r in rows) / max(1, sum(r['n_matches'] for r in rows)) * 100)}


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = load_rows()
    assert len(rows) == 1200, f'Expected 1200 method / budget trials, got {len(rows)}'
    keys = {(r['scene'], r['target'], r['condition'], r['level'], r['method'], r['budget']) for r in rows}
    assert len(keys) == len(rows), 'Duplicate trial keys'
    for r in rows:
        assert 0 <= r['n_correct'] <= r['n_matches'] <= min(r['n_ref'], r['n_target'])
        assert 0 <= r['precision'] <= 1 and r['total_ms'] >= 0
        assert r['success_3px'] <= r['success_5px'] <= r['success_10px']
        assert bool(r['success_3px']) == (r['corner_error_px'] < 3)
    main_rows = [r for r in rows if r['budget'] == 1024]
    assert len(main_rows) == 720
    by_condition = []
    for condition, level in [('clean', 0), ('gamma', .5), ('gamma', .75), ('gamma', 1.5), ('gamma', 2), ('blur', 1), ('blur', 2), ('blur', 3), ('blur', 4)]:
        for method in METHODS:
            selected = [r for r in main_rows if r['condition'] == condition and r['level'] == level and r['method'] == method]
            assert len(selected) == 40
            by_condition.append(dict(condition=condition, level=level, method=method, **aggregate(selected)))
    overall = {method: aggregate([r for r in main_rows if r['method'] == method]) for method in METHODS}
    by_group = []
    for group in ['clean', 'gamma', 'blur']:
        for method in METHODS:
            selected = [r for r in main_rows if r['condition'] == group and r['method'] == method]
            by_group.append(dict(group=group, method=method, **aggregate(selected)))
    ablation = []
    for budget in [256, 512, 1024]:
        for method in METHODS:
            selected = [r for r in rows if r['budget'] == budget and r['method'] == method and
                        (r['condition'] == 'clean' or (r['condition'] in ['gamma', 'blur'] and r['level'] == 2))]
            assert len(selected) == 120
            ablation.append(dict(budget=budget, method=method, **aggregate(selected)))
    scene_table = []
    for scene in sorted({r['scene'] for r in rows}):
        for method in METHODS:
            scene_table.append(dict(scene=scene, method=method,
                                    **aggregate([r for r in main_rows if r['scene'] == scene and r['method'] == method])))
    # Resample scenes, not correlated image pairs / perturbations.
    rng = np.random.default_rng(0)
    draws = rng.integers(0, 8, (10000, 8))
    differences = {}
    for metric in ['precision_pct', 'success3_pct', 'correct_mean']:
        orb = [r[metric] for r in scene_table if r['method'] == 'ORB']
        sp = [r[metric] for r in scene_table if r['method'] == 'SuperPoint']
        delta = np.array(sp) - np.array(orb)
        boot = delta[draws].mean(axis=1)
        differences[metric] = {'superpoint_minus_orb': float(delta.mean()),
                               'scene_bootstrap_95_low': float(np.quantile(boot, .025)),
                               'scene_bootstrap_95_high': float(np.quantile(boot, .975))}
    save_csv(RESULTS / 'condition_summary.csv', by_condition)
    save_csv(RESULTS / 'group_summary.csv', by_group)
    save_csv(RESULTS / 'ablation_summary.csv', ablation)
    save_csv(RESULTS / 'scene_summary.csv', scene_table)
    summary = dict(overall=overall, groups=by_group, conditions=by_condition,
                   ablation=ablation, scenes=scene_table, paired_scene_bootstrap=differences,
                   total_rows=len(rows), main_image_pair_conditions=360,
                   failed_homographies=sum(not np.isfinite(r['corner_error_px']) for r in main_rows),
                   evaluation_scope='8 scenes; correlated conditions, not 360 independent scenes')
    (RESULTS / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    figures = RESULTS / 'figures'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 180})
    fig, axes = plt.subplots(2, 3, figsize=(11.7, 6.2), constrained_layout=True)
    metrics = [('precision_pct', 'Matching precision (%)'),
               ('correct_mean', 'Correct matches / image pair'),
               ('success3_pct', 'Homography success @3 px (%)')]
    for row_index, condition in enumerate(['gamma', 'blur']):
        for col, (metric, ylabel) in enumerate(metrics):
            ax = axes[row_index, col]
            for method in METHODS:
                values = [(c['level'], c[metric]) for c in by_condition if c['condition'] == condition and c['method'] == method]
                clean = next(c[metric] for c in by_condition if c['condition'] == 'clean' and c['method'] == method)
                values += [(1 if condition == 'gamma' else 0, clean)]
                values.sort()
                ax.plot([v[0] for v in values], [v[1] for v in values], 'o-', label=method,
                        color=COLORS[method], linewidth=1.8, markersize=4)
            ax.set_ylabel(ylabel)
            ax.set_xlabel('Target gamma (1 = unchanged)' if condition == 'gamma' else 'Additional blur sigma (pixels)')
            if metric.endswith('pct'):
                ax.set_ylim(0, 100)
            ax.grid(alpha=.18)
            if row_index == 0 and col == 0:
                ax.legend(frameon=False)
    fig.savefig(figures / 'robustness_curves.png')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.0), constrained_layout=True)
    for ax, (metric, ylabel) in zip(axes, metrics):
        for method in METHODS:
            values = [r for r in ablation if r['method'] == method]
            ax.plot([r['budget'] for r in values], [r[metric] for r in values], 'o-', color=COLORS[method], label=method)
        ax.set_xlabel('Top-k keypoint budget')
        ax.set_ylabel(ylabel)
        ax.set_xticks([256, 512, 1024])
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False)
    fig.savefig(figures / 'keypoint_ablation.png')
    plt.close(fig)
    # Fixed scene / target / condition selection, specified before looking at the result.
    for scene, target, condition, level in [('graf', 2, 'clean', 0), ('leuven', 6, 'gamma', 2),
                                            ('trees', 6, 'blur', 2), ('bark', 6, 'clean', 0)]:
        images = [Image.open(RESULTS / 'matches' / f'{scene}_{target}_{condition}_{level}_{m}.png').convert('RGB') for m in METHODS]
        width = max(im.width for im in images)
        height = sum(im.height for im in images) + 8
        montage = Image.new('RGB', (width, height), 'white')
        y = 0
        for im in images:
            montage.paste(im, (0, y)); y += im.height + 8
        montage.save(figures / f'case_{scene}.jpg', quality=90)
    print(json.dumps({'overall': overall, 'groups': by_group,
                      'paired_scene_bootstrap': differences,
                      'validated_trials': len(rows)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
