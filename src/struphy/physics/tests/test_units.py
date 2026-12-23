import pytest

from struphy.io.options import BaseUnits
from struphy.physics.physics import ConstantsOfNature, Units


@pytest.mark.mpi_skip
@pytest.mark.parametrize("velocity_scale", ["light", "alfvén", "cyclotron", "thermal"])
@pytest.mark.parametrize("Z_bulk", [1, -1, 2, -2])
def test_units_positive_for_any_charge_sign(velocity_scale, Z_bulk):
    """The derived units are positive and independent of the sign of the bulk charge (issue #825)."""
    base = BaseUnits(x=0.7, B=2.5, n=1.3, kBT=3.0)
    units = Units(base)
    units.derive_units(velocity_scale=velocity_scale, A_bulk=2, Z_bulk=Z_bulk)
    units_flipped = Units(base)
    units_flipped.derive_units(velocity_scale=velocity_scale, A_bulk=2, Z_bulk=-Z_bulk)

    for name in ("v", "t", "p", "rho", "j"):
        assert getattr(units, name) > 0.0, name
        assert getattr(units, name) == getattr(units_flipped, name), name


@pytest.mark.mpi_skip
def test_cyclotron_time_unit_is_inverse_cyclotron_frequency():
    units = Units(BaseUnits(x=0.7, B=2.5))
    units.derive_units(velocity_scale="cyclotron", A_bulk=2, Z_bulk=-1)
    con = ConstantsOfNature()
    assert units.t == pytest.approx(2 * con.mH / (con.e * 2.5))


@pytest.mark.mpi_skip
def test_cyclotron_units_need_charged_bulk():
    units = Units()
    with pytest.raises(AssertionError):
        units.derive_units(velocity_scale="cyclotron", A_bulk=1, Z_bulk=0)


@pytest.mark.mpi_skip
@pytest.mark.parametrize("model_cls", ["Vlasov", "VlasovMaxwellQuasiNeutral"])
@pytest.mark.parametrize("charge_number", [1, -1, -2])
def test_cyclotron_scale_epsilon_carries_charge_sign(model_cls, charge_number):
    """For the cyclotron velocity scale, epsilon of the bulk species is sign(Z) and the time unit positive, so a
    negatively charged bulk species (e.g. electrons) gives the same equations as overriding epsilon=-1 (issue #825)."""
    from struphy import models

    model = getattr(models, model_cls)(charge_number=charge_number)
    assert model.velocity_scale == "cyclotron"
    assert model.units.t > 0.0
    params = model.bulk_species.equation_params
    assert params.epsilon == pytest.approx(1.0 if charge_number > 0 else -1.0)
    assert params.alpha * charge_number > 0.0
