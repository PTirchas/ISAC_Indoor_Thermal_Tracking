"""Prespecified generator interventions with common scene/noise keys."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import qmc


@dataclass(frozen=True)
class Stress:
    id: str
    thermal_noise: float = 1.0
    rcs: float = 1.0
    diffuse: int = 18
    specular: int = 6
    blockage_db: float = 22.0
    retry_rho: float = 0.65
    rf_offset_db: float = 0.0
    erasure_rho: float = 0.35
    erasure_scale: float = 1.0
    thermal_structure: str = "iid"
    rf_structure: str = "nominal"
    lag: int = 0


NOMINAL = Stress("M00")
MILD = Stress("M12-mild", thermal_noise=1.5, rcs=.5, diffuse=12,
              blockage_db=12, rf_offset_db=-3, erasure_rho=.5)
SEVERE = Stress("M12-severe", thermal_noise=3, rcs=.25, diffuse=6,
                blockage_db=6, retry_rho=.9, rf_offset_db=-6, erasure_rho=.8,
                erasure_scale=1.5, thermal_structure="rows", rf_structure="long-tail", lag=1)
JOINT_DESIGN_SEED = 5260913


def sweep() -> tuple[Stress, ...]:
    scenarios = [NOMINAL]
    for group, field, values in (
        ("M01", "thermal_noise", [.5, 1.5, 2, 3]),
        ("M02", "rcs", [.25, .5, 2]),
        ("M03", "diffuse", [6, 12, 30, 48]),
        ("M04", "specular", [2, 4, 10]),
        ("M05", "blockage_db", [6, 12, 30]),
        ("M06", "retry_rho", [0, .5, .9, .99]),
        ("M07", "rf_offset_db", [-3, -6]),
        ("M08", "thermal_structure", ["rows", "smooth", "hot-pulse"]),
        ("M09", "rf_structure", ["long-tail", "null"]),
        ("M10", "lag", [1, 2]),
    ):
        scenarios.extend(replace(NOMINAL, id=f"{group}-{value}", **{field: value}) for value in values)
    scenarios.extend((
        Stress("M07-burst", erasure_rho=.85, erasure_scale=1.5),
        Stress("M11-thermal", thermal_noise=2, thermal_structure="hot-pulse"),
        Stress("M11-rf", rf_offset_db=-6, erasure_rho=.8, erasure_scale=1.5),
        Stress("M11-both", thermal_noise=2, thermal_structure="hot-pulse",
               rf_offset_db=-6, erasure_rho=.8, erasure_scale=1.5),
        Stress("M12-noise-rcs", thermal_noise=2, rcs=.5), MILD, SEVERE,
    ))
    diffuse_counts = np.array([6, 12, 18, 30, 48])
    points = qmc.LatinHypercube(d=6, seed=JOINT_DESIGN_SEED).random(16)
    for index, (noise, rcs, diffuse, block, rho, rf) in enumerate(points):
        scenarios.append(Stress(
            id=f"M12-lhs-{index + 1:02d}", thermal_noise=float(.5 + 2.5 * noise),
            rcs=float(.25 * 8 ** rcs), diffuse=int(diffuse_counts[int(diffuse * 5)]),
            blockage_db=float(6 + 24 * block), retry_rho=float(.99 * rho),
            rf_offset_db=float(-6 * rf),
        ))
    assert len({scenario.id for scenario in scenarios}) == len(scenarios)
    return tuple(scenarios)
