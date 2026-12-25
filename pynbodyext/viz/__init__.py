"""Build scenes from simulation measurements, observe them and reopen stored products."""

from typing import TYPE_CHECKING, Any

from pynbodyext._routes import VIZ as _VIZ
from pynbodyext.util._module_aliases import lazy_export as _lazy_export

if TYPE_CHECKING:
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
    from pynbodyext.extensions.properties.voronoi import VoronoiMeasurement
    from pynbodyext.imaging.image import ImageData, RGBImage
    from pynbodyext.imaging.volume import (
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
    from pynbodyext.util.camera import Camera

    from ._panels import PanelGrid, Partition, RayLink, panels, partition
    from .browser import TileBrowser
    from .colors import Bivariate, bivariate, color_limits
    from .diagnostics import MeshSlice, RayProfile, mesh_slice, mesh_slices, ray_profile
    from .effects import hdr_rgb, particle_preview, surface_rgb
    from .grid_io import write_grid
    from .images import image
    from .interactive import CameraLink, Explorer, explore, link, replay
    from .interactive.particle_viewer import ParticleViewer, explore_particles
    from .layers import Panel
    from .leaves import LeafVolume
    from .motion import ParticleMotion
    from .particle_remote import RemoteParticles, serve_particles
    from .particle_scene import ParticleScene, particles
    from .response import TransferProfile, transfer_profile
    from .rigs import cubemap, stereo, write_frames
    from .sampling import SpatialIndex
    from .scenes import Scene, grid, interpolate, observe_timeline, prepare_mesh, resample, scene
    from .storage import HDF5Storage, load
    from .surfaces import Surface, first_surface
    from .tiles import TileProgress, TileWindow, read_tiles, write_tiles
    from .tracking import GalaxyTrack
    from .xray import XRayMaps, xray_maps


def __getattr__(name: str) -> Any:
    """Resolve only the defining module of the requested public name."""
    return _lazy_export(globals(), _VIZ, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _VIZ.keys())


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
