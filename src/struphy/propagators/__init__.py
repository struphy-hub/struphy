import importlib
from typing import TYPE_CHECKING

# class name -> module defining it, resolved on first access by __getattr__ below
_LAZY_IMPORTS = {
    "AdiabaticPhi": "struphy.propagators.adiabatic_phi",
    "AdiabaticPoissonSolve": "struphy.propagators.adiabatic_poisson_solve",
    "BackgroundCurrent": "struphy.propagators.background_current",
    "BackgroundPressureGradient": "struphy.propagators.background_pressure_gradient",
    "BackgroundQGradient": "struphy.propagators.background_q_gradient",
    "CurlCurlSolve": "struphy.propagators.curl_curl_solve",
    "CurrentCoupling5DCurlb": "struphy.propagators.current_coupling_5d_curlb",
    "CurrentCoupling5DCurlb1form": "struphy.propagators.current_coupling_5d_curlb_1form",
    "CurrentCoupling5DDensity": "struphy.propagators.current_coupling_5d_density",
    "CurrentCoupling5DDensity1form": "struphy.propagators.current_coupling_5d_density_1form",
    "CurrentCoupling5DGradB": "struphy.propagators.current_coupling_5d_gradb",
    "CurrentCoupling5DGradB1form": "struphy.propagators.current_coupling_5d_gradb_1form",
    "CurrentCoupling6DCurrent": "struphy.propagators.current_coupling_6d_current",
    "CurrentCoupling6DCurrent1form": "struphy.propagators.current_coupling_6d_current_1form",
    "CurrentCoupling6DDensity": "struphy.propagators.current_coupling_6d_density",
    "CurrentCoupling6DDensity1form": "struphy.propagators.current_coupling_6d_density_1form",
    "DriftKineticMaxwellCoupling": "struphy.propagators.drift_kinetic_maxwell_coupling",
    "DriftKineticPullbackRK4": "struphy.propagators.drift_kinetic_pullback_rk4",
    "EfieldWeightsCoupling": "struphy.propagators.efield_weights_coupling",
    "FaradayExtended": "struphy.propagators.faraday_extended",
    "GyrokineticPoissonSolve": "struphy.propagators.gyrokinetic_poisson_solve",
    "Hall": "struphy.propagators.hall",
    "HasegawaWakataniStep": "struphy.propagators.hasegawa_wakatani_step",
    "IdealOhmApar": "struphy.propagators.ideal_ohm_apar",
    "ImplicitDiffusion": "struphy.propagators.implicit_diffusion",
    "JxBCold": "struphy.propagators.jxb_cold",
    "Magnetosonic": "struphy.propagators.magnetosonic",
    "MagnetosonicCrossB0": "struphy.propagators.magnetosonic_cross_b0",
    "MagnetosonicUniform": "struphy.propagators.magnetosonic_uniform",
    "MaxwellWeakAmpere": "struphy.propagators.maxwell_weak_ampere",
    "MomentumAdvection": "struphy.propagators.momentum_advection",
    "OhmCold": "struphy.propagators.ohm_cold",
    "ParallelAmperePullback": "struphy.propagators.parallel_ampere_pullback",
    "PoissonSolve": "struphy.propagators.poisson_solve",
    "PressureCoupling6D": "struphy.propagators.pressure_coupling_6d",
    "PushDeterministicDiffusion": "struphy.propagators.push_deterministic_diffusion",
    "PushEta": "struphy.propagators.push_eta",
    "PushEtaPC": "struphy.propagators.push_eta_pc",
    "PushGuidingCenterBxEstar": "struphy.propagators.push_guiding_center_bx_estar",
    "PushGuidingCenterBxEstar1form": "struphy.propagators.push_guiding_center_bx_estar_1form",
    "PushGuidingCenterParallel": "struphy.propagators.push_guiding_center_parallel",
    "PushGuidingCenterParallel1form": "struphy.propagators.push_guiding_center_parallel_1form",
    "PushRandomDiffusion": "struphy.propagators.push_random_diffusion",
    "PushVinForceField": "struphy.propagators.push_v_in_force_field",
    "PushVinSPHpressure": "struphy.propagators.push_v_in_sph_pressure",
    "PushVinViscousPotential": "struphy.propagators.push_v_in_viscous_potential",
    "PushVxB": "struphy.propagators.push_vxb",
    "PushVxB1form": "struphy.propagators.push_vxb_1form",
    "ShearAlfvenB1": "struphy.propagators.shear_alfven_b1",
    "ShearAlfvenCurlCurlCurrentCoupling5D": "struphy.propagators.shear_alfven_curl_curl_current_coupling_5d",
    "ShearAlfvenCurlCurlPropagator": "struphy.propagators.shear_alfven_curl_curl_propagator",
    "ShearAlfvenCurrentCoupling5D": "struphy.propagators.shear_alfven_current_coupling_5d",
    "ShearAlfvenNonlinear": "struphy.propagators.shear_alfven_nonlinear",
    "ShearAlfvenPropagator": "struphy.propagators.shear_alfven_propagator",
    "SoundWaveLinear": "struphy.propagators.sound_wave_linear",
    "SoundWaveLinearWithQ": "struphy.propagators.sound_wave_linear_with_q",
    "SoundWaveNonlinearWithQ": "struphy.propagators.sound_wave_nonlinear_with_q",
    "TimeDependentSource": "struphy.propagators.time_dependent_source",
    "TwoFluidQuasiNeutralFull": "struphy.propagators.two_fluid_quasi_neutral_full",
    "VariationalAlfvenEvolve": "struphy.propagators.variational_alfven_evolve",
    "VariationalDensityEvolve": "struphy.propagators.variational_density_evolve",
    "VariationalEntropyEvolve": "struphy.propagators.variational_entropy_evolve",
    "VariationalLinearAlfvenEvolve": "struphy.propagators.variational_linear_alfven_evolve",
    "VariationalLinearEvolve": "struphy.propagators.variational_linear_base",
    "VariationalLinearSoundEvolve": "struphy.propagators.variational_linear_sound_evolve",
    "VariationalMagFieldEvolve": "struphy.propagators.variational_mag_field_evolve",
    "VariationalMomentumAdvection": "struphy.propagators.variational_momentum_advection",
    "VariationalNonlinearPBEvolve": "struphy.propagators.variational_nonlinear_pb_evolve",
    "VariationalPBEvolve": "struphy.propagators.variational_pb_evolve",
    "VariationalQBEvolve": "struphy.propagators.variational_qb_evolve",
    "VariationalResistivity": "struphy.propagators.variational_resistivity",
    "VariationalSoundEvolve": "struphy.propagators.variational_sound_evolve",
    "VariationalViscosity": "struphy.propagators.variational_viscosity",
    "VlasovAmpereCoupling": "struphy.propagators.vlasov_ampere_coupling",
    "VlasovMaxwellCoupling": "struphy.propagators.vlasov_maxwell_coupling",
}

if TYPE_CHECKING:  # static analysis and IDEs see the eager imports
    from struphy.propagators.adiabatic_phi import AdiabaticPhi
    from struphy.propagators.adiabatic_poisson_solve import AdiabaticPoissonSolve
    from struphy.propagators.background_current import BackgroundCurrent
    from struphy.propagators.background_pressure_gradient import BackgroundPressureGradient
    from struphy.propagators.background_q_gradient import BackgroundQGradient
    from struphy.propagators.curl_curl_solve import CurlCurlSolve
    from struphy.propagators.current_coupling_5d_curlb import CurrentCoupling5DCurlb
    from struphy.propagators.current_coupling_5d_curlb_1form import CurrentCoupling5DCurlb1form
    from struphy.propagators.current_coupling_5d_density import CurrentCoupling5DDensity
    from struphy.propagators.current_coupling_5d_density_1form import CurrentCoupling5DDensity1form
    from struphy.propagators.current_coupling_5d_gradb import CurrentCoupling5DGradB
    from struphy.propagators.current_coupling_5d_gradb_1form import CurrentCoupling5DGradB1form
    from struphy.propagators.current_coupling_6d_current import CurrentCoupling6DCurrent
    from struphy.propagators.current_coupling_6d_current_1form import CurrentCoupling6DCurrent1form
    from struphy.propagators.current_coupling_6d_density import CurrentCoupling6DDensity
    from struphy.propagators.current_coupling_6d_density_1form import CurrentCoupling6DDensity1form
    from struphy.propagators.drift_kinetic_maxwell_coupling import DriftKineticMaxwellCoupling
    from struphy.propagators.drift_kinetic_pullback_rk4 import DriftKineticPullbackRK4
    from struphy.propagators.efield_weights_coupling import EfieldWeightsCoupling
    from struphy.propagators.faraday_extended import FaradayExtended
    from struphy.propagators.gyrokinetic_poisson_solve import GyrokineticPoissonSolve
    from struphy.propagators.hall import Hall
    from struphy.propagators.hasegawa_wakatani_step import HasegawaWakataniStep
    from struphy.propagators.ideal_ohm_apar import IdealOhmApar
    from struphy.propagators.implicit_diffusion import ImplicitDiffusion
    from struphy.propagators.jxb_cold import JxBCold
    from struphy.propagators.magnetosonic import Magnetosonic
    from struphy.propagators.magnetosonic_cross_b0 import MagnetosonicCrossB0
    from struphy.propagators.magnetosonic_uniform import MagnetosonicUniform
    from struphy.propagators.maxwell_weak_ampere import MaxwellWeakAmpere
    from struphy.propagators.momentum_advection import MomentumAdvection
    from struphy.propagators.ohm_cold import OhmCold
    from struphy.propagators.parallel_ampere_pullback import ParallelAmperePullback
    from struphy.propagators.poisson_solve import PoissonSolve
    from struphy.propagators.pressure_coupling_6d import PressureCoupling6D
    from struphy.propagators.push_deterministic_diffusion import PushDeterministicDiffusion
    from struphy.propagators.push_eta import PushEta
    from struphy.propagators.push_eta_pc import PushEtaPC
    from struphy.propagators.push_guiding_center_bx_estar import PushGuidingCenterBxEstar
    from struphy.propagators.push_guiding_center_bx_estar_1form import PushGuidingCenterBxEstar1form
    from struphy.propagators.push_guiding_center_parallel import PushGuidingCenterParallel
    from struphy.propagators.push_guiding_center_parallel_1form import PushGuidingCenterParallel1form
    from struphy.propagators.push_random_diffusion import PushRandomDiffusion
    from struphy.propagators.push_v_in_force_field import PushVinForceField
    from struphy.propagators.push_v_in_sph_pressure import PushVinSPHpressure
    from struphy.propagators.push_v_in_viscous_potential import PushVinViscousPotential
    from struphy.propagators.push_vxb import PushVxB
    from struphy.propagators.push_vxb_1form import PushVxB1form
    from struphy.propagators.shear_alfven_b1 import ShearAlfvenB1
    from struphy.propagators.shear_alfven_curl_curl_current_coupling_5d import ShearAlfvenCurlCurlCurrentCoupling5D
    from struphy.propagators.shear_alfven_curl_curl_propagator import ShearAlfvenCurlCurlPropagator
    from struphy.propagators.shear_alfven_current_coupling_5d import ShearAlfvenCurrentCoupling5D
    from struphy.propagators.shear_alfven_nonlinear import ShearAlfvenNonlinear
    from struphy.propagators.shear_alfven_propagator import ShearAlfvenPropagator
    from struphy.propagators.sound_wave_linear import SoundWaveLinear
    from struphy.propagators.sound_wave_linear_with_q import SoundWaveLinearWithQ
    from struphy.propagators.sound_wave_nonlinear_with_q import SoundWaveNonlinearWithQ
    from struphy.propagators.time_dependent_source import TimeDependentSource
    from struphy.propagators.two_fluid_quasi_neutral_full import TwoFluidQuasiNeutralFull
    from struphy.propagators.variational_alfven_evolve import VariationalAlfvenEvolve
    from struphy.propagators.variational_density_evolve import VariationalDensityEvolve
    from struphy.propagators.variational_entropy_evolve import VariationalEntropyEvolve
    from struphy.propagators.variational_linear_alfven_evolve import VariationalLinearAlfvenEvolve
    from struphy.propagators.variational_linear_base import VariationalLinearEvolve
    from struphy.propagators.variational_linear_sound_evolve import VariationalLinearSoundEvolve
    from struphy.propagators.variational_mag_field_evolve import VariationalMagFieldEvolve
    from struphy.propagators.variational_momentum_advection import VariationalMomentumAdvection
    from struphy.propagators.variational_nonlinear_pb_evolve import VariationalNonlinearPBEvolve
    from struphy.propagators.variational_pb_evolve import VariationalPBEvolve
    from struphy.propagators.variational_qb_evolve import VariationalQBEvolve
    from struphy.propagators.variational_resistivity import VariationalResistivity
    from struphy.propagators.variational_sound_evolve import VariationalSoundEvolve
    from struphy.propagators.variational_viscosity import VariationalViscosity
    from struphy.propagators.vlasov_ampere_coupling import VlasovAmpereCoupling
    from struphy.propagators.vlasov_maxwell_coupling import VlasovMaxwellCoupling

__all__ = [
    "AdiabaticPhi",
    "AdiabaticPoissonSolve",
    "BackgroundCurrent",
    "BackgroundPressureGradient",
    "BackgroundQGradient",
    "CurlCurlSolve",
    "CurrentCoupling5DCurlb",
    "CurrentCoupling5DCurlb1form",
    "CurrentCoupling5DDensity",
    "CurrentCoupling5DDensity1form",
    "CurrentCoupling5DGradB",
    "CurrentCoupling5DGradB1form",
    "CurrentCoupling6DCurrent",
    "CurrentCoupling6DCurrent1form",
    "CurrentCoupling6DDensity",
    "CurrentCoupling6DDensity1form",
    "DriftKineticMaxwellCoupling",
    "DriftKineticPullbackRK4",
    "EfieldWeightsCoupling",
    "FaradayExtended",
    "GyrokineticPoissonSolve",
    "Hall",
    "HasegawaWakataniStep",
    "IdealOhmApar",
    "ImplicitDiffusion",
    "JxBCold",
    "Magnetosonic",
    "MagnetosonicCrossB0",
    "MagnetosonicUniform",
    "MaxwellWeakAmpere",
    "MomentumAdvection",
    "OhmCold",
    "ParallelAmperePullback",
    "PoissonSolve",
    "PressureCoupling6D",
    "PushDeterministicDiffusion",
    "PushEta",
    "PushEtaPC",
    "PushGuidingCenterBxEstar",
    "PushGuidingCenterBxEstar1form",
    "PushGuidingCenterParallel",
    "PushGuidingCenterParallel1form",
    "PushRandomDiffusion",
    "PushVinForceField",
    "PushVinSPHpressure",
    "PushVinViscousPotential",
    "PushVxB",
    "PushVxB1form",
    "ShearAlfvenB1",
    "ShearAlfvenCurlCurlCurrentCoupling5D",
    "ShearAlfvenCurlCurlPropagator",
    "ShearAlfvenCurrentCoupling5D",
    "ShearAlfvenNonlinear",
    "ShearAlfvenPropagator",
    "SoundWaveLinear",
    "SoundWaveLinearWithQ",
    "SoundWaveNonlinearWithQ",
    "TimeDependentSource",
    "TwoFluidQuasiNeutralFull",
    "VariationalAlfvenEvolve",
    "VariationalDensityEvolve",
    "VariationalEntropyEvolve",
    "VariationalLinearAlfvenEvolve",
    "VariationalLinearEvolve",
    "VariationalLinearSoundEvolve",
    "VariationalMagFieldEvolve",
    "VariationalMomentumAdvection",
    "VariationalNonlinearPBEvolve",
    "VariationalPBEvolve",
    "VariationalQBEvolve",
    "VariationalResistivity",
    "VariationalSoundEvolve",
    "VariationalViscosity",
    "VlasovAmpereCoupling",
    "VlasovMaxwellCoupling",
]


def __getattr__(name: str):
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value  # cache: later lookups bypass __getattr__
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_IMPORTS))
