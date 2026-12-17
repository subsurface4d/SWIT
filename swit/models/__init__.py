"""Parameter→model Map operators and synthetic model builders.

Almost everything in this package is a **map**: a
:class:`~swit.models.base.Map` operator whose domain is a parameter space
and whose range is a :class:`~swit.core.spaces.ModelSpace`. Docs always
call the vector ``m``. The full public catalog is re-exported flat (see
``__all__``): grid transfer, basis expansions (RBF/B-spline/DCT),
constitutive conversions (impedance/ratio, VTI anisotropy, inverse
quality factor, empirical single-velocity expansions), geologic
primitives, CO2 rock physics, and empirical relation factories. The one
non-Map corner is :mod:`~swit.models.synthetic`: plain-numpy ``build_*``
helpers that construct simple velocity models and perturbations for
tests, tutorials, and initial-model design.
"""

from swit.models.base import Map
from swit.models.basis import BSplineMap, DCTMap, RBFMap
from swit.models.constitutive import (
    InvQMap,
    IpIsRhoMap,
    VpEmpiricalMap,
    VpIpMap,
    VpMap,
    VpRatioIpMap,
    VpRhoMap,
    VpVnmoEtaMap,
    VpVsIpMap,
    VpVsRhoMap,
    VsEmpiricalMap,
)
from swit.models.empirical import (
    make_brocher_vp_to_ro,
    make_brocher_vp_to_vs,
    make_brocher_vs_to_vp,
    make_castagna_eq,
    make_gardner_eq,
)
from swit.models.geologic import (
    UNITS,
    FaultMap,
    GeoMap,
    LevelSetMap,
    LevelSetSaltMap,
    MagmaMap,
    RockUnit,
    SedimentaryBasinMap,
    SubductionMap,
    VonKarmanMap,
    VoronoiMap,
)
from swit.models.grid import GridMap
from swit.models.layered import LayeredMap
from swit.models.rock import (
    BatzleWangBrine,
    BrieMixing,
    CO2RockPhysicsMap,
    GassmannFluidSubstitution,
    HertzMindlin,
)
from swit.models.synthetic import (
    build_checkerboard,
    build_ellipse_anomaly,
    build_gaussian_anomaly,
    build_layered_model,
    build_marmousi2_nearsurface,
)

__all__ = [
    # geologic
    "UNITS",
    # basis
    "BSplineMap",
    # rock physics
    "BatzleWangBrine",
    "BrieMixing",
    "CO2RockPhysicsMap",
    "DCTMap",
    "FaultMap",
    "GassmannFluidSubstitution",
    "GeoMap",
    # grid
    "GridMap",
    "HertzMindlin",
    # anisotropy and attenuation
    "InvQMap",
    # constitutive
    "IpIsRhoMap",
    # layered (1-D stack -> lateral-invariant grid)
    "LayeredMap",
    "LevelSetMap",
    "LevelSetSaltMap",
    "MagmaMap",
    # base
    "Map",
    "RBFMap",
    "RockUnit",
    "SedimentaryBasinMap",
    "SubductionMap",
    "VonKarmanMap",
    "VoronoiMap",
    # empirical expansions
    "VpEmpiricalMap",
    "VpIpMap",
    "VpMap",
    "VpRatioIpMap",
    "VpRhoMap",
    "VpVnmoEtaMap",
    "VpVsIpMap",
    "VpVsRhoMap",
    "VsEmpiricalMap",
    # synthetic builders
    "build_checkerboard",
    "build_ellipse_anomaly",
    "build_gaussian_anomaly",
    "build_layered_model",
    "build_marmousi2_nearsurface",
    # empirical relations
    "make_brocher_vp_to_ro",
    "make_brocher_vp_to_vs",
    "make_brocher_vs_to_vp",
    "make_castagna_eq",
    "make_gardner_eq",
]
