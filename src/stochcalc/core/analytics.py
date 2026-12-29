import numpy as np


class PathAnalyzer:
    @staticmethod
    def first_passage_time(times: np.ndarray, paths: np.ndarray, barrier: float) -> np.ndarray:
        x0 = paths[:, 0, :]
        up = barrier >= x0
        crossed = np.where(up[:, np.newaxis, :], paths >= barrier, paths <= barrier)
        hit = crossed.any(axis=1)
        first_idx = crossed.argmax(axis=1)
        fpt = np.where(hit, times[first_idx], np.nan)
        return fpt

    @staticmethod
    def maximum_drawdown(paths: np.ndarray) -> np.ndarray:
        peaks = np.maximum.accumulate(paths, axis=1)
        strictly_positive = np.all(paths > 0.0, axis=1)
        relative = (paths - peaks) / np.where(peaks == 0.0, 1.0, peaks)
        absolute = paths - peaks
        drawdowns = np.where(strictly_positive[:, np.newaxis, :], relative, absolute)
        return np.min(drawdowns, axis=1)

    @staticmethod
    def realized_quadratic_variation(paths: np.ndarray) -> np.ndarray:
        differences = np.diff(paths, axis=1)
        return np.sum(differences**2, axis=1)
