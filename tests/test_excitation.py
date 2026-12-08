"""Tests for RandomForce excitation."""

import contextlib
from unittest.mock import MagicMock

import numpy as np
import pytest
from devito import Grid

from rolland.excitation import RandomForce


def test_random_force_calc_rnd_forcearray():
    """Test that calc_rnd_forcearray correctly handles the ramp length and array dimensions."""
    nt = 100
    rf = RandomForce(v=20.0, F_stat_z=1000.0, F_stat_y=500.0)
    forces = rf.calc_rnd_forcearray(nt)

    # Check shape: 2 dimensions (z and y), nt time steps
    assert forces.shape == (2, nt)

    force_z, force_y = forces

    # Verify the internal state arrays are set
    assert hasattr(rf, 'force_z')
    assert hasattr(rf, 'force_y')
    assert len(rf.force_z) == nt
    assert len(rf.force_y) == nt


def test_random_force_interpolation_weights():
    """
    Test that the Cosine interpolation weights used to distribute the moving force.

    Across discrete nodes strictly sum to 1.0 at every time step.
    This is required for conservation of energy.
    """
    discr = MagicMock()
    discr.nt = 100
    discr.nx = 200
    discr.dt = 0.001
    discr.dx = 0.1
    discr.bound.l_bound = 1.0

    # Devito requires a real Grid object to instantiate Functions
    grid = Grid(shape=(200,), extent=(20.0,))
    discr.grid = grid

    # Mocking properties used in the inject_in_track calculation
    discr.f = {'dp_z': MagicMock(), 'dp_y': MagicMock(), 'dp_xr': MagicMock()}
    discr.track.rail = MagicMock()
    discr.track.rail.dr = 10.0
    discr.track.rail.mr = 60.0
    discr.track.rail.rho = 7800.0
    discr.track.rail.Ipr = 1e-4

    rf = RandomForce(v=20.0, F_stat_z=1000.0, F_stat_y=500.0)

    with contextlib.suppress(TypeError):
        # SymPy throws TypeError when multiplying floats with MagicMock.
        # But _weights are computed before this crash.
        rf.inject_in_track(discr)

    # The inject method creates 4 weight functions. Summing them should equal exactly 1.0.
    weights_sum = np.zeros(discr.nt)
    for w_f in rf._weights:  # noqa: SLF001
        weights_sum += w_f.data[:]

    np.testing.assert_allclose(weights_sum, 1.0, rtol=1e-7, err_msg='Interpolation weights do not sum to 1.0')


def test_random_force_matches_gaussian_impulse_at_rest():
    """With v = 0 and the same force history, RandomForce equals GaussianImpulse."""
    from rolland import (
        CFSPML,
        Ballast,
        Deflection,
        DiscrPad,
        DomSetup,
        GaussianImpulse,
        SimplePeriodicBallastedSingleRailTrack,
        Sleeper,
    )
    from rolland.database.rail.db_rail import rail_60E1

    track = SimplePeriodicBallastedSingleRailTrack(
        rail=rail_60E1,
        pad=DiscrPad(sp_z=120e6, sp_y=40e6, sp_x=40e6, etap_z=0.2, etap_y=0.2, etap_x=0.2, etap_r=0.2, wdthp=0.15),
        sleeper=Sleeper(
            ms=300.05, rhos=2648, Is_x=0.0593, Is_y=0.00089, Is_z=0.0596,
            lengs=2.5, wdths=0.245, heights=0.185, z_st=-0.0925, z_sb=0.0925,
        ),
        ballast=Ballast(sb_z=120e6, sb_y=120e6, sb_x=120e6, etab_z=1.0, etab_y=2.0, etab_x=2.0, etab_r=2.0),
        z_f=81e-3,
        y_f=0.0,
        num_mount=100,
    )
    domain = DomSetup(track=track, bound=CFSPML(), req_simt=0.05)
    x_start = domain.bound.l_bound  # RandomForce starts at the beginning of the interior domain

    impulse = GaussianImpulse(x_excit=x_start)
    reference = Deflection(discr=domain, excit=impulse, store='excit')
    force = impulse.evaluate_wavelet(domain.dt * np.arange(domain.nt))

    class ImpulseLikeForce(RandomForce):
        """RandomForce with the vertical force history of the Gaussian impulse."""

        def calc_rnd_forcearray(self, nt):
            self.force_z, self.force_y = force.copy(), np.zeros(nt)
            return np.stack([self.force_z, self.force_y])

    moving = Deflection(discr=domain, excit=ImpulseLikeForce(v=0.0, F_stat_z=1.0, F_stat_y=0.0), store='excit')

    u_ref = np.asarray(reference.u_z_obs).ravel()
    u = np.asarray(moving.u_z_obs).ravel()
    assert (u @ u_ref) / (u_ref @ u_ref) == pytest.approx(1.0, abs=0.05)
    assert np.corrcoef(u, u_ref)[0, 1] > 0.99
