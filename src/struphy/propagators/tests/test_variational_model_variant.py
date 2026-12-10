"""The variant ``model`` of the variational propagators is a constructor argument, set by the model; the option
``model`` of their ``Options`` is deprecated (old parameter files and run metadata)."""

import logging

import pytest

from struphy.propagators.variational_alfven_evolve import VariationalAlfvenEvolve
from struphy.propagators.variational_density_evolve import VariationalDensityEvolve
from struphy.propagators.variational_entropy_evolve import VariationalEntropyEvolve
from struphy.propagators.variational_linear_sound_evolve import VariationalLinearSoundEvolve
from struphy.propagators.variational_mag_field_evolve import VariationalMagFieldEvolve
from struphy.propagators.variational_pb_evolve import VariationalPBEvolve
from struphy.propagators.variational_qb_evolve import VariationalQBEvolve
from struphy.propagators.variational_resistivity import VariationalResistivity
from struphy.propagators.variational_sound_evolve import VariationalSoundEvolve
from struphy.propagators.variational_viscosity import VariationalViscosity

# each propagator with its default variant and another valid one
CASES = [
    (VariationalAlfvenEvolve, "full", "linear"),
    (VariationalDensityEvolve, "barotropic", "pressureless"),
    (VariationalEntropyEvolve, "full", None),
    (VariationalLinearSoundEvolve, "linear_q", "linear_p"),
    (VariationalMagFieldEvolve, "full", "linear"),
    (VariationalPBEvolve, "full_p", "perturbative"),
    (VariationalQBEvolve, "full_q", "linear_q"),
    (VariationalResistivity, "full", "full_p"),
    (VariationalSoundEvolve, "full_q", "perturbative_q"),
    (VariationalViscosity, "full", "full_q"),
]


@pytest.mark.mpi_skip
@pytest.mark.parametrize("cls, default, other", CASES, ids=[c[0].__name__ for c in CASES])
def test_model_variant_constructor(cls, default, other):
    """The variant is a constructor argument with the former default of the option, checked against the allowed
    values; the option ``model`` defaults to None."""
    assert cls().model == default
    if other is not None:
        assert cls(model=other).model == other
    with pytest.raises(AssertionError):
        cls(model="no_such_variant")
    assert cls.Options().model is None


@pytest.mark.mpi_skip
@pytest.mark.parametrize("cls, default, other", CASES, ids=[c[0].__name__ for c in CASES])
def test_deprecated_model_option(cls, default, other, caplog):
    """The deprecated option ``model`` warns; a value different from the variant of the propagator raises an error
    at the start of ``allocate`` (before anything is allocated)."""
    prop = cls()
    with caplog.at_level(logging.WARNING, logger="struphy"):
        options = prop.Options(model=default)
    assert "deprecated" in caplog.text
    # the same variant: accepted (allocation then fails only for want of a Derham)
    prop.options = options
    with pytest.raises(Exception) as excinfo:
        prop.allocate()
    assert "does not match the variant" not in str(excinfo.value)
    # a different variant: rejected
    if other is not None:
        prop.options = prop.Options(model=other)
        with pytest.raises(ValueError, match="does not match the variant"):
            prop.allocate()
