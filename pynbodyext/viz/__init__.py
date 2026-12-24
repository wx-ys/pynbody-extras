"""Build scenes from simulation measurements, observe them and reopen stored products."""

from typing import TYPE_CHECKING, Any

from pynbodyext.calculate import (
    ImagePlan,
    ImagePost,
    Observation,
    ObservationPlan,
    RenderPlan,
    View,
    VolumeData,
    VolumePlan,
    VolumePost,
    VoronoiData,
    view,
)
from pynbodyext.imaging.image import ImageData, RGBImage
from pynbodyext.imaging.volume import (
    Camera,
    CameraPath,
    CameraSample,
    CameraTimeline,
    EvolutionFrame,
    JointScene,
    MeshFields,
    MeshIndex,
    MeshInterpolator,
    MultibandImage,
    Renderable,
    RenderResult,
    StellarLayer,
    TransferFunction,
    VolumeSequence,
    VoronoiVolume,
)
from pynbodyext.properties import VoronoiMeasurement

from .diagnostics import MeshSlice, RayProfile, mesh_slice, mesh_slices, ray_profile
from .effects import hdr_rgb, particle_preview, surface_rgb
from .grid_io import write_grid
from .leaves import LeafVolume
from .motion import ParticleMotion
from .particle_remote import RemoteParticles, serve_particles
from .particle_scene import ParticleScene, particles
from .response import TransferProfile, transfer_profile
from .rigs import cubemap, stereo, write_frames
from .sampling import SpatialIndex
from .scenes import Scene, grid, image, interpolate, observe_timeline, prepare_mesh, resample, scene
from .storage import HDF5Storage, load
from .surfaces import Surface, first_surface
from .tiles import TileProgress, TileWindow, read_tiles, write_tiles
from .tracking import GalaxyTrack
from .xray import XRayMaps, xray_maps

if TYPE_CHECKING:
    from ._panels import PanelGrid, Partition, RayLink, panels, partition
    from .browser import TileBrowser
    from .colors import Bivariate, bivariate, color_limits
    from .interactive import CameraLink, Explorer, explore, link, replay
    from .interactive.particle_viewer import ParticleViewer, explore_particles
    from .layers import Panel


def __getattr__(name: str) -> Any:
    """Import a presentation module only when one of its exports is requested."""
    if name in {"PanelGrid", "Partition", "RayLink", "panels", "partition"}:
        from . import _panels

        return getattr(_panels, name)
    if name == "Panel":
        from .layers import Panel

        return Panel
    if name == "TileBrowser":
        from .browser import TileBrowser

        return TileBrowser
    if name in {"Bivariate", "bivariate", "color_limits"}:
        from . import colors

        return getattr(colors, name)
    if name in {"CameraLink", "Explorer", "explore", "link", "replay"}:
        from . import interactive

        return getattr(interactive, name)
    if name in {"ParticleViewer", "explore_particles"}:
        from .interactive import particle_viewer

        return getattr(particle_viewer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include the deferred plotting exports in interactive completion."""
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "Surface",
    "first_surface",
    "Explorer",
    "CameraLink",
    "explore",
    "link",
    "replay",
    "hdr_rgb",
    "particle_preview",
    "ParticleScene",
    "ParticleMotion",
    "cubemap",
    "stereo",
    "write_frames",
    "particles",
    "RemoteParticles",
    "serve_particles",
    "ParticleViewer",
    "explore_particles",
    "surface_rgb",
    "Bivariate",
    "bivariate",
    "color_limits",
    "SpatialIndex",
    "Scene",
    "XRayMaps",
    "xray_maps",
    "Panel",
    "PanelGrid",
    "Partition",
    "RayLink",
    "panels",
    "partition",
    "LeafVolume",
    "TransferProfile",
    "transfer_profile",
    "TileWindow",
    "TileBrowser",
    "GalaxyTrack",
    "TileProgress",
    "read_tiles",
    "write_tiles",
    "MeshSlice",
    "MeshFields",
    "MeshIndex",
    "prepare_mesh",
    "write_grid",
    "MeshInterpolator",
    "interpolate",
    "resample",
    "RayProfile",
    "mesh_slice",
    "mesh_slices",
    "ray_profile",
    "scene",
    "observe_timeline",
    "image",
    "grid",
    "view",
    "load",
    "HDF5Storage",
    "ImageData",
    "RGBImage",
    "ImagePlan",
    "ImagePost",
    "VolumePlan",
    "VolumePost",
    "VolumeData",
    "VoronoiData",
    "VoronoiVolume",
    "VoronoiMeasurement",
    "View",
    "Observation",
    "ObservationPlan",
    "RenderPlan",
    "Renderable",
    "RenderResult",
    "Camera",
    "CameraPath",
    "CameraSample",
    "CameraTimeline",
    "EvolutionFrame",
    "JointScene",
    "MultibandImage",
    "StellarLayer",
    "TransferFunction",
    "VolumeSequence",
]
