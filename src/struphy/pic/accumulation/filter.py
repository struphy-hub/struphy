import logging
from dataclasses import dataclass, field, replace
from typing import Callable

import cunumpy as xp
import numpy as np
from feectools.linalg.basic import LinearOperator
from scipy.fft import fftn, ifftn, irfft, rfft

from struphy.feec.psydac_derham import Derham
from struphy.io.options import LiteralOptions
from struphy.pic.accumulation.kernels.apply_three_point_filter_3d import apply_three_point_filter_3d


@dataclass
class FilterParameters:
    """Parameters for the AccumFilter class.

    Parameters
    ----------
    use_filter : LiteralOptions.OptsFilter | None
        ``"fourier_in_tor"`` (keep the Fourier ``modes`` along eta_3), ``"three_point"`` (smoothing, ``repeat`` times
        with ``alpha``), ``"hybrid"`` (both) or ``"fourier_mask"`` (keep the 3D Fourier modes selected by ``keep``).
    modes : tuple[int, ...]
        Mode numbers along eta_3 kept by ``"fourier_in_tor"``.
    repeat : int
        Number of passes of ``"three_point"``.
    alpha : float
        Weight of ``"three_point"``.
    k_perp_min : float, optional
        For ``"fourier_mask"`` (serializable form, used by the propagators that support it): remove the Fourier modes
        with :math:`k_\\perp <` ``k_perp_min`` (in the units of the domain) in a slab with a uniform magnetic field,
        see :func:`field_aligned_mask` (the mask is built at the allocation of the propagator).
    n_max : tuple of int, optional
        With ``k_perp_min``: largest kept mode number per logical direction (default: 2/3 of the largest mode number
        of the grid in each direction).
    keep : callable or array of bool, optional
        For ``"fourier_mask"``, instead of ``k_perp_min``: ``keep(n1, n2, n3)`` returns True for the Fourier mode
        numbers that are kept (integer arrays broadcast against each other, with n in [-N/2, N/2) along each
        periodic direction of N coefficients, and n = 0 along a non-periodic direction, which is not transformed);
        or a boolean array of shape (N1, N2, N3) in FFT order (1 along a non-periodic direction). The mask is made
        symmetric under n -> -n (real fields). Not serialized (run metadata, restarts): prefer ``k_perp_min``.
        With a non-periodic direction (e.g. Dirichlet walls in x), ``k_perp_min`` acts on the wave vector of the
        periodic directions only; the walls add :math:`k_x \\geq \\pi / L_x`.
    """

    use_filter: LiteralOptions.OptsFilter | None = None
    modes: tuple[int, ...] = (1,)
    repeat: int = 1
    alpha: float = 0.5
    k_perp_min: float | None = None
    n_max: tuple | None = None
    keep: Callable | np.ndarray | None = field(default=None, compare=False, metadata={"serialize": False})


class AccumFilter:
    """
    Callable filter that applies one of:
      - 'fourier_in_tor'
      - 'three_point'
      - 'hybrid' (three_point, then fourier_in_tor)
      - 'fourier_mask' (keep the 3D Fourier modes of ``params.keep``: a symmetric projector on the coefficients of
        periodic splines, which removes exactly these Fourier modes of the field; works with domain decomposition)
    """

    def __init__(self, params: FilterParameters, derham: Derham, space_id: str):
        self._params = params if params is not None else FilterParameters()
        self._derham = derham
        self._space_id = space_id

        self._form = derham.space_to_form[space_id]
        self._form_int = 0 if self._form == "v" else int(self._form)

    @property
    def params(self) -> FilterParameters:
        return self._params

    @property
    def derham(self):
        """Discrete Derham complex on the logical unit cube."""
        return self._derham

    @property
    def space_id(self):
        """Space identifier for the matrix/vector (H1, Hcurl, Hdiv, L2 or H1vec) to be accumulated into."""
        return self._space_id

    @property
    def form(self):
        """p-form("0", "1", "2", "3") to be accumulated into."""
        return self._form

    @property
    def form_int(self):
        """Integer notation of p-form("0", "1", "2", "3") to be accumulated into."""
        return self._form_int

    def __call__(self, vec):
        """
        Apply the chosen filter to `vec` in-place and return it.

        Parameters
        ----------
        vec : BlockVector
            Accumulated vector object.
        """
        use = self.params.use_filter
        if use is None:
            return vec  # nothing to do

        if use == "fourier_in_tor":
            self._apply_toroidal_fourier_filter(vec, self._params.modes)

        elif use == "three_point":
            self._apply_three_point(vec, repeat=self._params.repeat, alpha=self._params.alpha)

        elif use == "hybrid":
            self._apply_three_point(vec, repeat=self._params.repeat, alpha=self._params.alpha)
            self._apply_toroidal_fourier_filter(vec, self._params.modes)

        elif use == "fourier_mask":
            self._apply_fourier_mask(vec)

        else:
            raise NotImplementedError(
                "The type of filter must be 'fourier_in_tor', 'three_point', 'hybrid' or 'fourier_mask'."
            )

        return vec

    @property
    def fourier_axes(self) -> tuple[int, ...]:
        """The logical directions with periodic splines, along which ``"fourier_mask"`` transforms."""
        return tuple(i for i, periodic in enumerate(self.derham.spl_kind) if periodic)

    def _mask(self, npts: tuple) -> np.ndarray:
        """Boolean mask of the kept Fourier modes (FFT order along the periodic directions) for coefficient arrays of
        shape ``npts``, symmetric under n -> -n (cached per shape). Along a non-periodic direction the mask is
        evaluated at the mode number 0 and constant (that direction is not transformed)."""
        if not hasattr(self, "_masks"):
            self._masks = {}
        npts = tuple(int(n) for n in npts)
        if npts not in self._masks:
            axes = self.fourier_axes
            shape = tuple(N if i in axes else 1 for i, N in enumerate(npts))
            keep = self.params.keep
            assert keep is not None, 'use_filter="fourier_mask" needs FilterParameters.keep.'
            if callable(keep):
                n = [np.rint(np.fft.fftfreq(N) * N).astype(int) for N in shape]
                mask = np.asarray(keep(n[0][:, None, None], n[1][None, :, None], n[2][None, None, :]), dtype=bool)
                mask = np.broadcast_to(mask, shape).copy()
            else:
                mask = np.asarray(keep, dtype=bool)
                assert mask.shape == shape, f"keep has shape {mask.shape}, expected {shape} (coefficients {npts})."
            # real fields: keep n only if -n is kept too
            neg = mask[np.ix_(*[np.mod(-np.arange(N), N) for N in shape])]
            mask = mask & neg
            # e.g. k_perp_min with walls: b0 in the plane of the periodic directions, no wave vector across b0
            assert mask.any(), (
                f'use_filter="fourier_mask" keeps no Fourier mode of the coefficients {npts} (Fourier directions '
                f"{self.fourier_axes}): the filter would remove the whole field."
            )
            self._masks[npts] = mask
        return self._masks[npts]

    def _apply_fourier_mask(self, vec):
        """Keep the Fourier modes of ``params.keep`` of each component along the periodic directions: the global
        coefficient array is gathered on all ranks of the Derham communicator, transformed with an FFT along the
        periodic directions, masked and transformed back; each rank writes its own part (collective). Non-periodic
        directions (e.g. Dirichlet walls) are not transformed: the filter is then a projector on the Fourier modes
        of the other directions, for every coefficient along the non-periodic one. Meant for small grids: every call
        gathers the whole array on every rank (an allgather and a full FFT per component)."""
        axes = self.fourier_axes
        assert axes, 'use_filter="fourier_mask" needs periodic splines in at least one direction.'
        comm = self.derham.comm
        parallel = comm is not None and comm.Get_size() > 1
        for _, comp, starts, ends in self._yield_dir_components(vec):
            space = comp.space
            npts = tuple(space.npts)
            local = tuple(slice(p * m, p * m + e - s + 1) for p, m, s, e in zip(space.pads, space.shifts, starts, ends))
            block = np.array(comp._data[local])
            pieces = comm.allgather((tuple(starts), tuple(ends), block)) if parallel else [(starts, ends, block)]
            full = np.zeros(npts)
            for st, en, blk in pieces:
                full[tuple(slice(a, b + 1) for a, b in zip(st, en))] = blk
            coeffs = fftn(full, axes=axes)
            coeffs *= self._mask(npts)
            full = ifftn(coeffs, axes=axes).real
            comp._data[local] = full[tuple(slice(a, b + 1) for a, b in zip(starts, ends))]
        vec.update_ghost_regions()

    def _yield_dir_components(self, vec):
        """
        Yields (axis, comp_vec, starts, ends) for each directions.
        - For scalar accumulations ('H1','L2'): yields (0, vec, starts, ends).
        - Otherwise: yields (axis, vec[axis], starts, ends) for axis=0,1,2.
        """
        if self.space_id in ("H1", "L2"):
            starts = self.derham.coeff_spaces[self.form].starts
            ends = self.derham.coeff_spaces[self.form].ends

            yield 0, vec, starts, ends

        else:
            for axis in range(3):
                starts = self.derham.coeff_spaces[self.form][axis].starts
                ends = self.derham.coeff_spaces[self.form][axis].ends

                yield axis, vec[axis], starts, ends

    def _apply_three_point(self, vec, repeat: int, alpha: float):
        """
        Applying three point smoothing filter to the spline coefficients of the accumulated vector (``._data`` of the StencilVector):

        Parameters
        ----------
        vec : StencilVector | BlockVector

        repeat : int
            Number of repeatition.

        alpha : float
            Alpha factor of the smoothing filter.

        """

        num_elements = xp.array(self.derham.num_elements)
        spl_kind = xp.array(self.derham.spl_kind)
        degree = xp.array(self.derham.degree)
        components = [
            (axis, comp, xp.array(starts), xp.array(ends))
            for axis, comp, starts, ends in self._yield_dir_components(vec)
        ]

        for _ in range(repeat):
            for axis, comp, starts, ends in components:
                apply_three_point_filter_3d(
                    comp._data,
                    comp._data.copy(),  # the kernel reads the unfiltered neighbours from the copy
                    axis,
                    self.form_int,
                    num_elements,
                    spl_kind,
                    degree,
                    starts,
                    ends,
                    alpha,
                )

            vec.update_ghost_regions()

    def _apply_toroidal_fourier_filter(self, vec, modes: tuple[int, ...]):
        """
        Applying fourier filter to the spline coefficients of the accumulated vector (toroidal direction).

        Parameters
        ----------
        vec : BlockVector

        modes : tuple[int, ...]
            Mode numbers which are not filtered out.
        """

        tor_num_elements = self.derham.num_elements[2]
        modes = xp.asarray(modes, dtype=int)

        assert tor_num_elements >= 2 * int(xp.max(modes)), "num_elements[2] must be at least 2*max(modes)"
        assert self.derham.domain_decomposition.nprocs[2] == 1, "No domain decomposition along toroidal direction"

        pn = xp.asarray(self.derham.degree, dtype=int)
        ir = xp.empty(3, dtype=int)

        # rfft output length
        if (tor_num_elements % 2) == 0:
            vec_temp = xp.zeros(int(tor_num_elements / 2) + 1, dtype=complex)
        else:
            vec_temp = xp.zeros(int((tor_num_elements - 1) / 2) + 1, dtype=complex)

        for _, comp, starts, ends in self._yield_dir_components(vec):
            for i in range(3):
                ir[i] = int(ends[i] + 1 - starts[i])

            # filter along toroidal index (k direction)
            for i in range(ir[0]):
                ii = pn[0] + i
                for j in range(ir[1]):
                    jj = pn[1] + j

                    # forward FFT along toroidal line
                    line = rfft(comp._data[ii, jj, pn[2] : pn[2] + ir[2]])
                    vec_temp[:] = 0
                    vec_temp[modes] = line[modes]  # keep selected modes only

                    # inverse FFT back to real space, write in-place
                    comp._data[ii, jj, pn[2] : pn[2] + ir[2]] = irfft(vec_temp, n=tor_num_elements)

            comp.update_ghost_regions()


class FilteredOperator(LinearOperator):
    """The linear operator F A F of an operator A and a symmetric filter F (an AccumFilter)."""

    def __init__(self, operator: LinearOperator, accfilter: AccumFilter):
        self._operator = operator
        self._accfilter = accfilter
        self._tmp = operator.domain.zeros()

    @property
    def domain(self):
        return self._operator.domain

    @property
    def codomain(self):
        return self._operator.codomain

    @property
    def dtype(self):
        return self._operator.dtype

    def tosparse(self):
        raise NotImplementedError()

    def toarray(self):
        raise NotImplementedError()

    def transpose(self, conjugate=False):
        return FilteredOperator(self._operator.transpose(conjugate=conjugate), self._accfilter)

    def dot(self, v, out=None):
        if out is None:
            out = self.codomain.zeros()
        tmp = v.copy(out=self._tmp)
        tmp.update_ghost_regions()
        self._accfilter(tmp)
        self._operator.dot(tmp, out=out)
        out.update_ghost_regions()
        self._accfilter(out)
        return out


def field_aligned_mask(domain, equil, k_perp_min: float, n_max: tuple | None = None) -> Callable:
    r"""Mask for ``FilterParameters(use_filter="fourier_mask", keep=...)`` in a slab with a constant Jacobian (e.g.
    :class:`~struphy.geometry.domains.Cuboid`) and a uniform magnetic field: keep the Fourier modes with
    :math:`k_\perp \geq` ``k_perp_min`` (in the units of the domain) and :math:`|n_i| \leq` ``n_max[i]``.

    In the nearly field-aligned modes (:math:`k_\perp \to 0`) the field operators of the quasi-neutral drift-kinetic
    models (:math:`\sim k_\perp^2`) are much smaller than the electron response, and the control-variate weights of
    the electrons can grow; the grid-scale modes are the next weakest ones.

    Parameters
    ----------
    domain : Domain
        Mapping with a constant Jacobian (checked at a few points).
    equil : FluidEquilibriumWithB
        Equilibrium with a uniform ``unit_b_cart`` (checked at a few points).
    k_perp_min : float
        Smallest kept perpendicular wavenumber.
    n_max : tuple of int, optional
        Largest kept mode number per logical direction (default: no grid-scale cut).

    Returns
    -------
    keep : callable
        ``keep(n1, n2, n3)`` for integer mode-number arrays.
    """
    pts = np.array([0.1, 0.5, 0.9])
    dfs = np.asarray(domain.jacobian(pts, pts, pts))
    df = dfs[:, :, 0, 0, 0]
    assert np.allclose(dfs, df[:, :, None, None, None]), "field_aligned_mask needs a constant Jacobian."
    b = np.asarray(equil.unit_b_cart(pts, pts, pts)[0])
    b0 = b[:, 0, 0, 0]
    assert np.allclose(b, b0[:, None, None, None]), "field_aligned_mask needs a uniform magnetic field."
    df_inv_t = np.linalg.inv(df).T

    def keep(n1, n2, n3):
        n = np.broadcast_arrays(n1, n2, n3)
        # physical wave vector k = DF^{-T} (2 pi n)
        k = np.einsum("ij,j...->i...", df_inv_t, 2 * np.pi * np.array(n, dtype=float))
        k_par = np.einsum("i,i...->...", b0, k)
        k_perp = np.sqrt(np.maximum(np.einsum("i...,i...->...", k, k) - k_par**2, 0.0))
        out = k_perp >= k_perp_min
        if n_max is not None:
            for ni, nm in zip(n, n_max):
                out &= np.abs(ni) <= nm
        return out

    return keep


class ProjectedOperator(LinearOperator):
    """The linear operator P A P + (I - P) B (I - P) of an operator A, a symmetric projector P (an AccumFilter) and a
    regular operator B on the complement of P (default: the identity). Solving with it gives the solution of the
    projected system P A P x = P b in the range of P (for b in the range of P), also when A restricted to the
    complement of P is singular (e.g. the Schur operator of the quasi-neutral limit, whose filtered particle matrices
    vanish there). With a preconditioner of A, B should be the operator the preconditioner approximates, so that both
    blocks have the same scale (with the identity, a preconditioned Krylov solver stalls)."""

    def __init__(self, operator: LinearOperator, accfilter: "AccumFilter", complement: LinearOperator = None):
        self._operator = operator
        self._accfilter = accfilter
        self._complement = complement
        self._tmp = operator.domain.zeros()
        self._tmp2 = operator.domain.zeros()
        self._tmp3 = operator.codomain.zeros()

    @property
    def domain(self):
        return self._operator.domain

    @property
    def codomain(self):
        return self._operator.codomain

    @property
    def dtype(self):
        return self._operator.dtype

    def tosparse(self):
        raise NotImplementedError()

    def toarray(self):
        raise NotImplementedError()

    def transpose(self, conjugate=False):
        comp = None if self._complement is None else self._complement.transpose(conjugate=conjugate)
        return ProjectedOperator(self._operator.transpose(conjugate=conjugate), self._accfilter, comp)

    def dot(self, v, out=None):
        if out is None:
            out = self.codomain.zeros()
        assert out is not v, "ProjectedOperator.dot needs out different from v."
        px = v.copy(out=self._tmp)
        px.update_ghost_regions()
        self._accfilter(px)
        self._operator.dot(px, out=out)
        out.update_ghost_regions()
        self._accfilter(out)
        # + (I - P) B (I - P) v
        rest = v.copy(out=self._tmp2)
        rest -= px
        rest.update_ghost_regions()
        if self._complement is not None:
            b_rest = self._complement.dot(rest, out=self._tmp3)
            b_rest.update_ghost_regions()
            p_b_rest = self._accfilter(b_rest.copy(out=self._tmp))
            b_rest -= p_b_rest
            out += b_rest
        else:
            out += rest
        out.update_ghost_regions()
        return out


def as_filter_params(value) -> "FilterParameters | None":
    """FilterParameters from an option value (also from its dict form in run metadata, which restores options whose
    default is None as dicts)."""
    if value is None or isinstance(value, FilterParameters):
        return value
    if isinstance(value, dict):
        value = dict(value)
        if value.get("n_max") is not None:
            value["n_max"] = tuple(value["n_max"])
        if value.get("modes") is not None:
            value["modes"] = tuple(value["modes"])
        return FilterParameters(**value)
    raise TypeError(f"filter_params must be FilterParameters, a dict or None, got {type(value)}.")


def resolve_filter_params(value, domain, equil, derham) -> "FilterParameters | None":
    """The filter parameters of a propagator option, ready for :class:`AccumFilter`: None if no filter; for
    ``use_filter="fourier_mask"`` with ``k_perp_min``, the mask of :func:`field_aligned_mask` (with the default
    ``n_max`` of 2/3 of the largest mode number of each direction)."""
    fp = as_filter_params(value)
    if fp is None or fp.use_filter is None:
        return None
    if fp.use_filter == "fourier_mask" and fp.keep is None:
        assert fp.k_perp_min is not None, 'use_filter="fourier_mask" needs k_perp_min or keep.'
        n_max = fp.n_max
        if n_max is None:
            n_max = tuple((2 * (n // 2)) // 3 for n in derham.num_elements)
        fp = replace(fp, keep=field_aligned_mask(domain, equil, fp.k_perp_min, tuple(n_max)))
    return fp
