"""Load the target of a grid conversion only when requested or inspected."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.images import ImagePlan
    from pynbodyext.calculate.bins.kinematics import KinematicsResult
    from pynbodyext.calculate.bins.profiles import GridProfilePlan, GridProfiles, ProfileData, ProfilePlan
    from pynbodyext.imaging.image import ImageData


def image_type() -> type[ImageData]:
    from pynbodyext.imaging.image import ImageData

    return ImageData


def image_plan_type() -> type[ImagePlan]:
    from pynbodyext.calculate.bins.images import ImagePlan

    return ImagePlan


def kinematics_type() -> type[KinematicsResult]:
    from pynbodyext.calculate.bins.kinematics import KinematicsResult

    return KinematicsResult


def profile_type() -> type[ProfileData]:
    from pynbodyext.calculate.bins.profiles import ProfileData

    return ProfileData


def profile_plan_type() -> type[ProfilePlan]:
    from pynbodyext.calculate.bins.profiles import ProfilePlan

    return ProfilePlan


def grid_profiles_type() -> type[GridProfiles]:
    from pynbodyext.calculate.bins.profiles import GridProfiles

    return GridProfiles


def grid_profile_plan_type() -> type[GridProfilePlan]:
    from pynbodyext.calculate.bins.profiles import GridProfilePlan

    return GridProfilePlan
