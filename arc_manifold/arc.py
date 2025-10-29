from functools import partial

import jax.numpy as np
from jax import jit

# vmap

# from jax_md.space import (
#     Space,
#     f32,
#     pairwise_displacement,
#     periodic_displacement,
#     periodic_shift,
#     raw_transform,
# )

# @jit
# def yz_2_sh(y, z, k):
#     # np.arctan2 takes (y,x). outputs in -pi,pi.
#     phi = np.arctan2(z, y)
#     # we want it from 0 to 2*pi
#     phi = np.where(phi < 0, 2 * np.pi + phi, phi)
#     r = (y**2 + z**2) ** 0.5
#     return (phi / k, r - 1 / k)
# @jit
# def sh_2_yz(s, h, k):
#     phi = s * k
#     r = h + 1 / k
#     return np.cos(phi) * r, np.sin(phi) * r

# jnp.mod(R + dR, side)

# def periodic_displacement(side: Box, dR: Array) -> Array:
#     """Wraps displacement vectors into a hypercube.

#     Args:
#       side: Specification of hypercube size. Either,
#         (a) float if all sides have equal length.
#         (b) ndarray(spatial_dim) if sides have different lengths.
#       dR: Matrix of displacements; `ndarray(shape=[..., spatial_dim])`.
#     Returns:
#       Matrix of wrapped displacements; `ndarray(shape=[..., spatial_dim])`.
#     """
#     return jnp.mod(dR + side * f32(0.5), side) - f32(0.5) * side


@jit
def xz_2_uh(x, z, k):
    # np.arctan2 takes (y,x). outputs in -pi,pi.
    phi = np.arctan2(k * x, 1 + k * z)
    phi += (2 * np.pi) * ((phi < 0) & (phi < -np.pi / 4))
    return (
        np.where(k == 0.0, x, phi / k),
        z + np.where(x == 0.0, 0.0, x * np.tan(phi / 2)),
    )


@jit
def uh_2_xz(s, h, k):
    phi = s * k
    d = s * np.sinc(phi / (2 * np.pi))
    return (
        d * np.cos(phi / 2) + h * np.sin(phi),
        -d * np.sin(phi / 2) + h * np.cos(phi),
    )


@jit
def manifold_inv(p, k):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    u, h = xz_2_uh(x, z, k)
    return np.stack([u, y, h], axis=-1)


@jit
def manifold(uvh, k):
    u, y, h = uvh[..., 0], uvh[..., 1], uvh[..., 2]
    x, z = uh_2_xz(u, h, k)
    return np.stack([x, y, z], axis=-1)


def make_arc_space(box, k: float):
    """
    Maps q=u,v,h to p=x,y,z
    Box is in q space, k is curvature
    h is distance to arc
    Arc curves in the xXz rotation
    Arc is extruded in the v direction.

    TODO:
        - performance:
            - filter on angle
    """

    mf = partial(manifold, k=k)
    mf_inv = partial(manifold_inv, k=k)

    @jit
    def periodic_difference(v, b):
        s = np.sign(v)
        return v - (s * v > b / 2) * s * b

    @jit
    def periodic_wrap(v, b):
        return v + ((v > b) * (-1) + (v < 0) * 1) * b

    @jit
    def wrap_vector(q):
        q01 = periodic_difference(q[..., :2], box[:2])
        return np.stack([q01[..., 0], q01[..., 1], q[..., 2]], axis=-1)

    @jit
    def wrap_point(q):
        q01 = periodic_wrap(q[..., :2], box[:2])
        return np.stack([q01[..., 0], q01[..., 1], q[..., 2]], axis=-1)

    @jit
    def displacement_fn(Ra, Rb, **kwargs):

        qa, qb = mf_inv(Ra), mf_inv(Rb)
        qab = qa - qb
        return mf(wrap_vector(qab))

    @jit
    def shift_fn(R, dR, **kwargs):
        q = mf_inv(R + dR)
        return mf(wrap_point(q))

    def rotation_matrix_2d(phi):
        return np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])

    phi = k * box[0]
    phi_c = np.cos(phi)
    phi_s = np.sin(phi)
    rot_phi_p = rotation_matrix_2d(phi)  # end to start
    rot_phi_0 = rotation_matrix_2d(0.0)
    rot_phi_m = rotation_matrix_2d(-phi)  # start to end
    rot_phi = np.stack([rot_phi_p, rot_phi_0, rot_phi_m], axis=0)

    @jit
    def shift_dt_r_p_m(dt, r, p, m, **kwargs):
        dr = dt * p / m
        q = mf_inv(r + dr)
        uv = q[..., :2]
        l_uv = box[:2]

        s_uv = (uv > l_uv) * (-1) + (uv < 0) * 1
        # -1: end to start
        # 0 : nothing
        # 1 : start to end

        q = q.at[..., :2].set(uv + l_uv * s_uv)

        r = mf(q)

        # on crossing boundary, rotate momentum

        px, pz = p[..., 0], p[..., 2]

        s_u = s_uv[..., 0]
        c = np.where(s_u == 0, 1, phi_c)
        s = np.where(s_u == 0, 0, -s_u * phi_s)

        px_n = px * c - pz * s
        pz_n = px * s + pz * c

        p = p.at[..., 0].set(px_n)
        p = p.at[..., 2].set(pz_n)

        return r, p

    shift_fn.shift_dt_r_p_m = shift_dt_r_p_m
    return (
        displacement_fn,
        shift_fn,
        (mf, mf_inv, (wrap_point, wrap_vector)),
    )
