"""Reproducible ORB / pretrained SuperPoint matching evaluation.

No model training, test-set tuning, RANSAC-as-ground-truth, or dropped failures.
See README.md for the protocol and original code / data attribution.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import statistics
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SCENES = ['bark', 'bikes', 'boat', 'graf', 'leuven', 'trees', 'ubc', 'wall']
CONDITIONS = [('clean', 0.0), ('gamma', 0.5), ('gamma', 0.75),
              ('gamma', 1.5), ('gamma', 2.0), ('blur', 1.0),
              ('blur', 2.0), ('blur', 3.0), ('blur', 4.0)]
FIELDS = ['scene', 'target', 'condition', 'level', 'method', 'budget',
          'n_ref', 'n_target', 'n_matches', 'n_correct', 'precision',
          'corner_error_px', 'success_3px', 'success_5px', 'success_10px',
          'extract_ref_ms', 'extract_target_ms', 'match_ms', 'ransac_ms',
          'total_ms', 'ransac_inliers']


def read_gray(path, max_side):
    # imdecode also supports Windows paths with non-ASCII characters.
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    height, width = image.shape
    scale = min(1.0, max_side / max(height, width))
    new_width = max(8, int(width * scale) // 8 * 8)
    new_height = max(8, int(height * scale) // 8 * 8)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    matrix = np.diag([new_width / width, new_height / height, 1.0])
    return resized, matrix


def transform(image, condition, level):
    if condition == 'clean':
        return image.copy()
    if condition == 'gamma':
        # I' = I ** gamma for I in [0,1]; gamma > 1 darkens the image.
        lut = np.round((np.arange(256, dtype=np.float64) / 255) ** level * 255).astype(np.uint8)
        return cv2.LUT(image, lut)
    if condition == 'blur':
        return cv2.GaussianBlur(image, (0, 0), level, borderType=cv2.BORDER_REFLECT101)
    raise ValueError(condition)


def warp(points, homography):
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ homography.T
    denominator = homogeneous[:, 2:3]
    with np.errstate(divide='ignore', invalid='ignore'):
        return homogeneous[:, :2] / denominator


class Extractors:
    def __init__(self):
        source = ROOT / '.cache' / 'superpoint_compat.py'
        spec = importlib.util.spec_from_file_location('superpoint_vendor', source)
        vendor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vendor)
        self.superpoint = vendor.SuperPointFrontend(
            str(ROOT / '.cache' / 'superpoint_v1.pth'),
            nms_dist=4, conf_thresh=0.015, nn_thresh=0.7, cuda=False)
        # A common detector candidate pool is used across top-k ablations.
        self.orb = cv2.ORB_create(nfeatures=1024)

    def extract(self, method, image):
        if method == 'ORB':
            keypoints, desc = self.orb.detectAndCompute(image, None)
            if desc is None:
                return np.empty((0, 2), np.float32), np.empty((0, 32), np.uint8)
            indices = np.argsort([-kp.response for kp in keypoints], kind='stable')[:1024]
            points = np.array([keypoints[i].pt for i in indices], np.float32)
            return points, np.ascontiguousarray(desc[indices])
        with torch.inference_mode():
            points, desc, _ = self.superpoint.run(image.astype(np.float32) / 255.0)
        if desc is None or points.shape[1] == 0:
            return np.empty((0, 2), np.float32), np.empty((0, 256), np.float32)
        indices = np.argsort(-points[2], kind='stable')[:1024]
        return (np.ascontiguousarray(points[:2, indices].T, dtype=np.float32),
                np.ascontiguousarray(desc[:, indices].T, dtype=np.float32))

    def timed(self, method, image, repeats):
        durations = []
        result = None
        for _ in range(repeats):
            start = time.perf_counter()
            result = self.extract(method, image)
            durations.append((time.perf_counter() - start) * 1000)
        return result[0], result[1], statistics.median(durations)


def evaluate(ref_features, target_features, method, budget, homography,
             shape, repeats, seed):
    p0, d0, t0 = ref_features
    p1, d1, t1 = target_features
    p0, d0, p1, d1 = p0[:budget], d0[:budget], p1[:budget], d1[:budget]
    norm = cv2.NORM_HAMMING if method == 'ORB' else cv2.NORM_L2
    matcher = cv2.BFMatcher(norm, crossCheck=True)
    times = []
    matches = []
    for _ in range(repeats):
        start = time.perf_counter()
        matches = list(matcher.match(d0, d1)) if len(d0) and len(d1) else []
        times.append((time.perf_counter() - start) * 1000)
    match_ms = statistics.median(times)
    indices0 = np.array([m.queryIdx for m in matches], dtype=int)
    indices1 = np.array([m.trainIdx for m in matches], dtype=int)
    matched0, matched1 = p0[indices0], p1[indices1]
    errors = np.linalg.norm(warp(matched0, homography) - matched1, axis=1)
    correct = np.isfinite(errors) & (errors < 3.0)
    estimate, mask = None, None
    durations = []
    for _ in range(repeats):
        cv2.setRNGSeed(seed)
        start = time.perf_counter()
        if len(matches) >= 4:
            try:
                estimate, mask = cv2.findHomography(matched0, matched1, cv2.RANSAC,
                                                   3.0, maxIters=5000, confidence=0.999)
            except cv2.error:
                estimate, mask = None, None
        durations.append((time.perf_counter() - start) * 1000)
    ransac_ms = statistics.median(durations)
    height, width = shape
    corners = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], float)
    corner_error = float('inf')
    if estimate is not None and np.isfinite(estimate).all():
        distances = np.linalg.norm(warp(corners, estimate) - warp(corners, homography), axis=1)
        if np.isfinite(distances).all():
            corner_error = float(distances.mean())
    metrics = dict(n_ref=len(p0), n_target=len(p1), n_matches=len(matches),
                   n_correct=int(correct.sum()), precision=float(correct.mean()) if len(correct) else 0.0,
                   corner_error_px=corner_error, success_3px=int(corner_error < 3),
                   success_5px=int(corner_error < 5), success_10px=int(corner_error < 10),
                   extract_ref_ms=t0, extract_target_ms=t1, match_ms=match_ms,
                   ransac_ms=ransac_ms, total_ms=t0 + t1 + match_ms + ransac_ms,
                   ransac_inliers=int(mask.sum()) if mask is not None else 0)
    return metrics, (matched0, matched1, correct)


def save_matches(path, image0, image1, data, label):
    height = max(image0.shape[0], image1.shape[0])
    width = image0.shape[1] + image1.shape[1]
    canvas = np.full((height + 38, width, 3), 250, np.uint8)
    canvas[38:38 + image0.shape[0], :image0.shape[1]] = cv2.cvtColor(image0, cv2.COLOR_GRAY2BGR)
    canvas[38:38 + image1.shape[0], image0.shape[1]:] = cv2.cvtColor(image1, cv2.COLOR_GRAY2BGR)
    points0, points1, correct = data
    # Fixed index sampling; no cherry-picking only the correct matches.
    indices = np.linspace(0, max(0, len(correct) - 1), min(80, len(correct)), dtype=int)
    for i in indices:
        a = tuple(np.round(points0[i] + [0, 38]).astype(int))
        b = tuple(np.round(points1[i] + [image0.shape[1], 38]).astype(int))
        color = (65, 185, 40) if correct[i] else (45, 45, 235)
        cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 2, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, b, 2, color, -1, cv2.LINE_AA)
    cv2.putText(canvas, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    path.parent.mkdir(exist_ok=True, parents=True)
    cv2.imencode('.png', canvas)[1].tofile(path)


def sanity_checks():
    points = np.array([[0., 0.], [10., 5.], [20., 30.], [5., 20.]])
    translation = np.array([[1., 0., 8.], [0., 1., -3.], [0., 0., 1.]])
    assert np.allclose(warp(points, translation), points + [8., -3.])
    source_scale, target_scale = np.diag([.5, .4, 1.]), np.diag([.3, .25, 1.])
    resized_h = target_scale @ translation @ np.linalg.inv(source_scale)
    assert np.allclose(warp(warp(points, source_scale), resized_h),
                       warp(warp(points, translation), target_scale))
    assert np.isfinite(warp(np.empty((0, 2)), translation)).all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--max-side', type=int, default=640)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    sanity_checks()
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    np.random.seed(0)
    torch.manual_seed(0)
    out = ROOT / ('results_smoke' if args.smoke else 'results')
    out.mkdir(exist_ok=True)
    scenes = ['graf'] if args.smoke else SCENES
    targets = [2] if args.smoke else list(range(2, 7))
    conditions = [('clean', 0.0)] if args.smoke else CONDITIONS
    csv_path = out / 'raw_results.csv'
    done = set()
    if args.resume and csv_path.exists():
        with csv_path.open(encoding='utf-8', newline='') as existing:
            for row in csv.DictReader(existing):
                done.add((row['scene'], int(row['target']), row['condition'], float(row['level']), row['method'], int(row['budget'])))
    config = dict(vars(args), scenes=scenes, targets=targets, conditions=conditions,
                  methods=['ORB', 'SuperPoint'], main_budget=1024, ablation_budgets=[256, 512, 1024],
                  precision_threshold_px=3, homography_success_threshold_px=3,
                  matching='mutual nearest neighbor, no distance threshold',
                  photometric_changes='target image only', device='CPU',
                  timing='median of repeated calls; reference features reused across targets; pair time includes both extraction times',
                  ablation='truncate common 1024-candidate feature pool; no inference speed-up claimed',
                  python=platform.python_version(), platform=platform.platform(),
                  torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__)
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    extractors = Extractors()
    # Warm up both methods. These calls are not part of the recorded timings.
    warm, _ = read_gray(ROOT / 'data' / 'graf' / 'img1.ppm', args.max_side)
    for method in ['ORB', 'SuperPoint']:
        extractors.extract(method, warm)
    started = time.perf_counter()
    append = args.resume and csv_path.exists()
    with csv_path.open('a' if append else 'w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        if not append:
            writer.writeheader()
        count = len(done)
        for scene in scenes:
            directory = ROOT / 'data' / scene
            reference, scale0 = read_gray(next(directory.glob('img1.*')), args.max_side)
            reference_features = {method: extractors.timed(method, reference, args.repeats)
                                  for method in ['ORB', 'SuperPoint']}
            for target in targets:
                original, scale1 = read_gray(next(directory.glob(f'img{target}.*')), args.max_side)
                homography_file = next(directory.glob(f'H1to{target}*'))
                ground_truth = scale1 @ np.loadtxt(homography_file) @ np.linalg.inv(scale0)
                for condition, level in conditions:
                    budgets = [1024]
                    if not args.smoke and (condition == 'clean' or (condition == 'gamma' and level == 2) or (condition == 'blur' and level == 2)):
                        budgets = [256, 512, 1024]
                    image = transform(original, condition, level)
                    for method in ['ORB', 'SuperPoint']:
                        keys = [(scene, target, condition, level, method, k) for k in budgets]
                        if all(key in done for key in keys):
                            continue
                        target_features = extractors.timed(method, image, args.repeats)
                        for budget, key in zip(budgets, keys):
                            if key in done:
                                continue
                            seed = int(hashlib.sha256(f'{scene}-{target}-{condition}-{level}-{method}-{budget}'.encode()).hexdigest()[:7], 16)
                            metrics, matches = evaluate(reference_features[method], target_features,
                                                        method, budget, ground_truth, reference.shape,
                                                        args.repeats, seed)
                            row = dict(scene=scene, target=target, condition=condition, level=level,
                                       method=method, budget=budget, **metrics)
                            writer.writerow(row)
                            output.flush()
                            count += 1
                            if budget == 1024 and target in [2, 6] and (condition == 'clean' or (condition in ['gamma', 'blur'] and level == 2)):
                                name = f'{scene}_{target}_{condition}_{level:g}_{method}.png'
                                label = f'{method} | {scene} 1-{target} | {condition}={level:g} | correct {metrics["n_correct"]}/{metrics["n_matches"]}'
                                save_matches(out / 'matches' / name, reference, image, matches, label)
                    print(f'{scene} 1-{target} {condition}={level:g}: {count} rows, {(time.perf_counter()-started):.1f}s', flush=True)
    (out / 'run_summary.json').write_text(json.dumps({'rows': count, 'wall_seconds': time.perf_counter()-started}, indent=2), encoding='utf-8')
    print('Finished:', csv_path, flush=True)


if __name__ == '__main__':
    main()
