from datetime import datetime

__all__ = ["RunTime", "infer_type"]


class RunTime:
    """Measures script running time"""

    def __init__(self):
        self._time = [datetime.now()]

    @property
    def split(self) -> str:
        self._time.append(datetime.now())
        return str(self._time[-1] - self._time[-2])

    @property
    def total(self) -> str:
        self._time.append(datetime.now())
        return str(self._time[-1] - self._time[0])


# Infer argument type - int, float, str, None
def infer_type(s):
    """Infers object type from str; returns str, int, float (or None)"""
    if s is None:
        return None
    try:
        s = float(s)
        if s // 1 == s:
            return int(s)
        return s
    except ValueError:
        return s
