import jax
import jax.numpy as np
import numpy as onp
from jax import jit, lax, random

jax.config.update("jax_enable_x64", True)

import jax

from jax_md import energy, partition, quantity, simulate, space


def do_one():
    jax.clear_caches()
    from jax._src.pjit import _process_in_axis_resources

    _process_in_axis_resources.cache_clear()

    lattice_constant = 1.37820
    N_rep = 10
    box_size = N_rep * lattice_constant
    # Using float32 for positions / velocities, but float64 for reductions.
    dtype = np.float32

    R = []
    for i in range(N_rep):
        for j in range(N_rep):
            for k in range(N_rep):
                R += [[i, j, k]]
    R = np.array(R, dtype=dtype) * lattice_constant
    N = R.shape[0]
    phi = N / (lattice_constant * N_rep) ** 3
    print(f"Created a system of {N} LJ particles with number density {phi:.3f}")

    format = partition.OrderedSparse

    displacement, shift = space.periodic(box_size)

    neighbor_fn, energy_fn = energy.lennard_jones_neighbor_list(
        displacement, box_size, r_cutoff=3.0, dr_threshold=1.0, format=format
    )

    dt = 5e-3

    force_fn = quantity.force(energy_fn)

    init, apply = simulate.nvt_nose_hoover(force_fn, shift, dt, kT=1.2)

    key = random.PRNGKey(0)

    if format is partition.Dense:
        nbrs = neighbor_fn.allocate(R, extra_capacity=55)
    else:
        nbrs = neighbor_fn.allocate(R)

    state = init(key, R, neighbor=nbrs)

    def step(i, state_and_nbrs):
        state, nbrs = state_and_nbrs
        nbrs = nbrs.update(state.position)
        return apply(state, neighbor=nbrs), nbrs

    import numpy as rnp

    box = rnp.zeros((3, 3), dtype=float)
    box[(0, 1, 2), (0, 1, 2)] = rnp.array(box_size)

    # compile
    lax.fori_loop(0, 10, step, (state, nbrs), unroll=False)


do_one()
do_one()
