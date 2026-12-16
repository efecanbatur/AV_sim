import numpy as np

class GeoProjector:
    def __init__(self, to_geo, step=100.0):
        """to_geo(x, y) -> (lat, lon) in deg"""
        lat0, lon0 = to_geo(0.0, 0.0)
        latx, lonx = to_geo(step, 0.0)
        laty, lony = to_geo(0.0, step)
        # J = d(lat, lon) / d(x, y)
        J = np.array([
            [(latx - lat0) / step, (laty - lat0) / step],
            [(lonx - lon0) / step, (lony - lon0) / step],
        ])
        self._ref = np.array([lat0, lon0])
        self._Jinv = np.linalg.inv(J)

    def to_xy(self, lat, lon):
        d = np.array([lat, lon]) - self._ref
        x, y = self._Jinv @ d
        return float(x), float(y)
