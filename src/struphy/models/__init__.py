"""This module contains all the models implemented in Struphy.
Each model is defined in its own submodule, and this __init__.py file
makes all the models available as ``from struphy.models import <Model>``.
Models are imported lazily: only the submodule of the requested model is loaded.
"""

import importlib
from typing import TYPE_CHECKING

# class name -> module defining it, resolved on first access by __getattr__ below
_LAZY_IMPORTS = {
    "BarotropicFluid": "struphy.models.barotropic_fluid",
    "ColdEulerSPH": "struphy.models.cold_euler_sph",
    "ColdFluid": "struphy.models.cold_fluid",
    "ColdPlasma": "struphy.models.cold_plasma",
    "ColdPlasmaVlasov": "struphy.models.cold_plasma_vlasov",
    "CompressibleFluid": "struphy.models.compressible_fluid",
    "CurlCurl": "struphy.models.curl_curl",
    "DeterministicParticleDiffusion": "struphy.models.deterministic_particle_diffusion",
    "DriftKineticAmpere": "struphy.models.drift_kinetic_ampere",
    "DriftKineticAmpereAdiabatic": "struphy.models.drift_kinetic_ampere_adiabatic",
    "DriftKineticAmpereTwoSpecies": "struphy.models.drift_kinetic_ampere_two_species",
    "DriftKineticElectromagneticTwoSpecies": "struphy.models.drift_kinetic_electromagnetic_two_species",
    "DriftKineticElectrostaticAdiabatic": "struphy.models.drift_kinetic_electrostatic_adiabatic",
    "DriftKineticElectrostaticTwoSpecies": "struphy.models.drift_kinetic_electrostatic_two_species",
    "DriftKineticMaxwell": "struphy.models.drift_kinetic_maxwell",
    "DriftKineticMaxwellTwoSpecies": "struphy.models.drift_kinetic_maxwell_two_species",
    "EulerSPH": "struphy.models.euler_sph",
    "GuidingCenter": "struphy.models.guiding_center",
    "GyrokineticPoisson": "struphy.models.gyrokinetic_poisson",
    "HasegawaWakatani": "struphy.models.hasegawa_wakatani",
    "IncompressibleNavierStokesSPH": "struphy.models.incompressible_navier_stokes_sph",
    "LinearEuler": "struphy.models.linear_euler",
    "LinearEulerWithQ": "struphy.models.linear_euler_with_q",
    "LinearExtendedMHDuniform": "struphy.models.linear_extended_mh_duniform",
    "LinearMHD": "struphy.models.linear_mhd",
    "LinearMHDDriftkineticCC": "struphy.models.linear_mhd_driftkinetic_cc",
    "LinearMHDVlasovCC": "struphy.models.linear_mhd_vlasov_cc",
    "LinearMHDVlasovPC": "struphy.models.linear_mhd_vlasov_pc",
    "LinearMHDWithQ": "struphy.models.linear_mhd_with_q",
    "LinearVlasovAmpereOneSpecies": "struphy.models.linear_vlasov_ampere_one_species",
    "LinearVlasovMaxwellOneSpecies": "struphy.models.linear_vlasov_maxwell_one_species",
    "Maxwell": "struphy.models.maxwell",
    "MHD": "struphy.models.mhd",
    "MHDWithP": "struphy.models.mhd_with_p",
    "MHDWithQ": "struphy.models.mhd_with_q",
    "PerturbativeEulerWithQ": "struphy.models.perturbative_euler_with_q",
    "PerturbativeMHDWithQ": "struphy.models.perturbative_mhd_with_q",
    "PerturbativeMHDWithQDriftkineticCC": "struphy.models.perturbative_mhd_with_q_driftkinetic_cc",
    "PerturbativeMHDWithQVlasovCC": "struphy.models.perturbative_mhd_with_q_vlasov_cc",
    "PerturbativeMHDWithQVlasovPC": "struphy.models.perturbative_mhd_with_q_vlasov_pc",
    "Poisson": "struphy.models.poisson",
    "RandomParticleDiffusion": "struphy.models.random_particle_diffusion",
    "ShearAlfven": "struphy.models.shear_alfven",
    "ToyDrift": "struphy.models.toy_drift",
    "TwoFluidQuasiNeutralToy": "struphy.models.two_fluid_quasi_neutral_toy",
    "VariationalLinearMHD": "struphy.models.variational_linear_mhd",
    "VariationalPerturbativeMHD": "struphy.models.variational_perturbative_mhd",
    "VariationalPerturbativeMHD_with_q": "struphy.models.variational_perturbative_mhd_with_q",
    "ViscoResistiveMHD": "struphy.models.visco_resistive_mhd",
    "ViscoResistiveMHDWithP": "struphy.models.visco_resistive_mhd_with_p",
    "ViscoResistiveMHDWithQ": "struphy.models.visco_resistive_mhd_with_q",
    "ViscousEulerSPH": "struphy.models.viscous_euler_sph",
    "ViscousFluid": "struphy.models.viscous_fluid",
    "Vlasov": "struphy.models.vlasov",
    "VlasovAmpereOneSpecies": "struphy.models.vlasov_ampere_one_species",
    "VlasovMaxwellOneSpecies": "struphy.models.vlasov_maxwell_one_species",
    "VlasovMaxwellQuasiNeutral": "struphy.models.vlasov_maxwell_quasi_neutral",
    "VlasovPauli": "struphy.models.vlasov_pauli",
    "VlasovPoissonAdiabatic": "struphy.models.vlasov_poisson_adiabatic",
    "VlasovPoissonAdiabaticPauli": "struphy.models.vlasov_poisson_adiabatic_pauli",
}

if TYPE_CHECKING:  # static analysis and IDEs see the eager imports
    from struphy.models.barotropic_fluid import BarotropicFluid
    from struphy.models.cold_euler_sph import ColdEulerSPH
    from struphy.models.cold_fluid import ColdFluid
    from struphy.models.cold_plasma import ColdPlasma
    from struphy.models.cold_plasma_vlasov import ColdPlasmaVlasov
    from struphy.models.compressible_fluid import CompressibleFluid
    from struphy.models.curl_curl import CurlCurl
    from struphy.models.deterministic_particle_diffusion import DeterministicParticleDiffusion
    from struphy.models.drift_kinetic_ampere import DriftKineticAmpere
    from struphy.models.drift_kinetic_ampere_adiabatic import DriftKineticAmpereAdiabatic
    from struphy.models.drift_kinetic_ampere_two_species import DriftKineticAmpereTwoSpecies
    from struphy.models.drift_kinetic_electromagnetic_two_species import DriftKineticElectromagneticTwoSpecies
    from struphy.models.drift_kinetic_electrostatic_adiabatic import DriftKineticElectrostaticAdiabatic
    from struphy.models.drift_kinetic_electrostatic_two_species import DriftKineticElectrostaticTwoSpecies
    from struphy.models.drift_kinetic_maxwell import DriftKineticMaxwell
    from struphy.models.drift_kinetic_maxwell_two_species import DriftKineticMaxwellTwoSpecies
    from struphy.models.euler_sph import EulerSPH
    from struphy.models.guiding_center import GuidingCenter
    from struphy.models.gyrokinetic_poisson import GyrokineticPoisson
    from struphy.models.hasegawa_wakatani import HasegawaWakatani
    from struphy.models.incompressible_navier_stokes_sph import IncompressibleNavierStokesSPH
    from struphy.models.linear_euler import LinearEuler
    from struphy.models.linear_euler_with_q import LinearEulerWithQ
    from struphy.models.linear_extended_mh_duniform import LinearExtendedMHDuniform
    from struphy.models.linear_mhd import LinearMHD
    from struphy.models.linear_mhd_driftkinetic_cc import LinearMHDDriftkineticCC
    from struphy.models.linear_mhd_vlasov_cc import LinearMHDVlasovCC
    from struphy.models.linear_mhd_vlasov_pc import LinearMHDVlasovPC
    from struphy.models.linear_mhd_with_q import LinearMHDWithQ
    from struphy.models.linear_vlasov_ampere_one_species import LinearVlasovAmpereOneSpecies
    from struphy.models.linear_vlasov_maxwell_one_species import LinearVlasovMaxwellOneSpecies
    from struphy.models.maxwell import Maxwell
    from struphy.models.mhd import MHD
    from struphy.models.mhd_with_p import MHDWithP
    from struphy.models.mhd_with_q import MHDWithQ
    from struphy.models.perturbative_euler_with_q import PerturbativeEulerWithQ
    from struphy.models.perturbative_mhd_with_q import PerturbativeMHDWithQ
    from struphy.models.perturbative_mhd_with_q_driftkinetic_cc import PerturbativeMHDWithQDriftkineticCC
    from struphy.models.perturbative_mhd_with_q_vlasov_cc import PerturbativeMHDWithQVlasovCC
    from struphy.models.perturbative_mhd_with_q_vlasov_pc import PerturbativeMHDWithQVlasovPC
    from struphy.models.poisson import Poisson
    from struphy.models.random_particle_diffusion import RandomParticleDiffusion
    from struphy.models.shear_alfven import ShearAlfven
    from struphy.models.toy_drift import ToyDrift
    from struphy.models.two_fluid_quasi_neutral_toy import TwoFluidQuasiNeutralToy
    from struphy.models.variational_linear_mhd import VariationalLinearMHD
    from struphy.models.variational_perturbative_mhd import VariationalPerturbativeMHD
    from struphy.models.variational_perturbative_mhd_with_q import VariationalPerturbativeMHD_with_q
    from struphy.models.visco_resistive_mhd import ViscoResistiveMHD
    from struphy.models.visco_resistive_mhd_with_p import ViscoResistiveMHDWithP
    from struphy.models.visco_resistive_mhd_with_q import ViscoResistiveMHDWithQ
    from struphy.models.viscous_euler_sph import ViscousEulerSPH
    from struphy.models.viscous_fluid import ViscousFluid
    from struphy.models.vlasov import Vlasov
    from struphy.models.vlasov_ampere_one_species import VlasovAmpereOneSpecies
    from struphy.models.vlasov_maxwell_one_species import VlasovMaxwellOneSpecies
    from struphy.models.vlasov_maxwell_quasi_neutral import VlasovMaxwellQuasiNeutral
    from struphy.models.vlasov_pauli import VlasovPauli
    from struphy.models.vlasov_poisson_adiabatic import VlasovPoissonAdiabatic
    from struphy.models.vlasov_poisson_adiabatic_pauli import VlasovPoissonAdiabaticPauli

__all__ = [
    "BarotropicFluid",
    "ColdEulerSPH",
    "ColdFluid",
    "ColdPlasma",
    "ColdPlasmaVlasov",
    "CompressibleFluid",
    "CurlCurl",
    "DeterministicParticleDiffusion",
    "DriftKineticAmpere",
    "DriftKineticAmpereAdiabatic",
    "DriftKineticAmpereTwoSpecies",
    "DriftKineticElectromagneticTwoSpecies",
    "DriftKineticElectrostaticAdiabatic",
    "DriftKineticElectrostaticTwoSpecies",
    "DriftKineticMaxwell",
    "DriftKineticMaxwellTwoSpecies",
    "EulerSPH",
    "GuidingCenter",
    "GyrokineticPoisson",
    "HasegawaWakatani",
    "IncompressibleNavierStokesSPH",
    "LinearEuler",
    "LinearEulerWithQ",
    "LinearExtendedMHDuniform",
    "LinearMHD",
    "LinearMHDDriftkineticCC",
    "LinearMHDVlasovCC",
    "LinearMHDVlasovPC",
    "LinearMHDWithQ",
    "LinearVlasovAmpereOneSpecies",
    "LinearVlasovMaxwellOneSpecies",
    "Maxwell",
    "MHD",
    "MHDWithP",
    "MHDWithQ",
    "PerturbativeEulerWithQ",
    "PerturbativeMHDWithQ",
    "PerturbativeMHDWithQDriftkineticCC",
    "PerturbativeMHDWithQVlasovCC",
    "PerturbativeMHDWithQVlasovPC",
    "Poisson",
    "RandomParticleDiffusion",
    "ShearAlfven",
    "ToyDrift",
    "TwoFluidQuasiNeutralToy",
    "VariationalLinearMHD",
    "VariationalPerturbativeMHD",
    "VariationalPerturbativeMHD_with_q",
    "ViscoResistiveMHD",
    "ViscoResistiveMHDWithP",
    "ViscoResistiveMHDWithQ",
    "ViscousEulerSPH",
    "ViscousFluid",
    "Vlasov",
    "VlasovAmpereOneSpecies",
    "VlasovMaxwellOneSpecies",
    "VlasovMaxwellQuasiNeutral",
    "VlasovPauli",
    "VlasovPoissonAdiabatic",
    "VlasovPoissonAdiabaticPauli",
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
