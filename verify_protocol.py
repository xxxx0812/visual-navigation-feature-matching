"""Numerical checks for the evaluation protocol, independent of either detector."""
import numpy as np
from experiment import evaluate, sanity_checks, warp


def main():
    sanity_checks()
    points = np.array([[5, 5], [80, 5], [80, 80], [5, 80], [40, 40], [30, 60]], np.float32)
    homography = np.array([[1., 0., 3.], [0., 1., 4.], [0., 0., 1.]])
    descriptors = np.eye(len(points), dtype=np.float32)
    ref = (points, descriptors, 0.)
    target = (warp(points, homography).astype(np.float32), descriptors, 0.)
    good, _ = evaluate(ref, target, 'SuperPoint', 1024, homography, (100, 100), 1, 0)
    assert good['precision'] == 1 and good['success_3px'] == 1
    assert good['corner_error_px'] < 1e-3
    # A consistently wrong transform can make RANSAC call every match an inlier.
    # It must still score zero against the independent ground-truth transform.
    wrong_target = (target[0] + [15., 0.], descriptors, 0.)
    wrong, _ = evaluate(ref, wrong_target, 'SuperPoint', 1024, homography, (100, 100), 1, 0)
    assert wrong['precision'] == 0 and wrong['success_3px'] == 0
    assert wrong['ransac_inliers'] == len(points)
    empty = (np.empty((0, 2), np.float32), np.empty((0, 256), np.float32), 0.)
    failed, _ = evaluate(empty, empty, 'SuperPoint', 1024, homography, (100, 100), 1, 0)
    assert failed['n_matches'] == 0 and failed['precision'] == 0
    assert failed['success_3px'] == 0 and np.isinf(failed['corner_error_px'])
    print('PASS: resized ground truth; known correct geometry; false RANSAC inliers; retained empty failures.')


if __name__ == '__main__':
    main()
