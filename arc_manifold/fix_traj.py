from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from netCDF4 import Dataset


@dataclass
class FixTraj:
    delta: int
    path: Path
    precision: float
    mode: str
    _file: Optional[Dataset] = field(init=False, default=None)
    _resume: bool = False

    def __call__(self, resume: bool):
        self._resume = resume
        return self

    def __enter__(self):
        assert self._file is None
        mode = "a" if self._resume else self.mode
        self._resume = False

        # Open or create NetCDF file
        self._file = Dataset(self.path, mode, format="NETCDF4")

        # Define dimensions if not resuming
        if mode != "a" or "step" not in self._file.dimensions:
            if "step" not in self._file.dimensions:
                self._file.createDimension("step", None)
            if "atom" not in self._file.dimensions:
                self._file.createDimension("atom", None)
            if "xyz" not in self._file.dimensions:
                self._file.createDimension("xyz", 3)

            # Create variables if they don't exist
            self._file.createVariable("coords", np.float32, ("step", "atom", "xyz"))
            self._file.createVariable("box", np.float32, ("step", "xyz", "xyz"))
            self._file.createVariable("time", np.float64, ("step",))
            self._file.createVariable("step", np.int64, ("step",))

        return self

    def __exit__(self, *exc_details):
        if self._file is not None:
            self._file.close()
            self._file = None

    def next(self, state):
        step = state.step
        m = step % self.delta
        return m == 0, (step - m) + self.delta

    def apply(self, state):
        now, step_next = self.next(state)
        if not now:
            return step_next

        coords = np.array(state.state.position, dtype=np.float32)
        box = np.array(state.box, dtype=np.float32)
        assert self._file is not None
        step_var = self._file.variables["step"]
        nsteps = len(step_var)

        # Append a new frame
        self._file.variables["coords"][nsteps:nsteps+1, :coords.shape[0], :] = coords[np.newaxis, :, :]
        self._file.variables["box"][nsteps:nsteps+1, :, :] = box[np.newaxis, :, :]
        self._file.variables["time"][nsteps] = state.time
        self._file.variables["step"][nsteps] = state.step

        self._file.sync()  # flush to disk
        return step_next