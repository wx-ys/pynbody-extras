"""Build scenes from simulation measurements, observe them and reopen stored products."""

from typing import TYPE_CHECKING, Any

from pynbodyext._routes import VIZ as _VIZ
from pynbodyext.util._module_aliases import lazy_export as _lazy_export

if TYPE_CHECKING:
    from pynbodyext.analysis.stellar_maps import stellar_phase as stellar_phase
    from pynbodyext.calculate import (
        ImagePlan as ImagePlan,
        ImagePost as ImagePost,
        Observation as Observation,
        ObservationPlan as ObservationPlan,
        RenderPlan as RenderPlan,
        View as View,
        VolumeData as VolumeData,
        VolumePlan as VolumePlan,
        VolumePost as VolumePost,
        VoronoiData as VoronoiData,
        view as view,
    )
    from pynbodyext.extensions.properties.voronoi import VoronoiMeasurement as VoronoiMeasurement
    from pynbodyext.imaging.image import ImageData as ImageData, RGBImage as RGBImage
    from pynbodyext.imaging.volume import (
        CameraPath as CameraPath,
        CameraSample as CameraSample,
        CameraTimeline as CameraTimeline,
        EvolutionFrame as EvolutionFrame,
        JointScene as JointScene,
        MeshFields as MeshFields,
        MeshIndex as MeshIndex,
        MeshInterpolator as MeshInterpolator,
        MultibandImage as MultibandImage,
        Renderable as Renderable,
        RenderResult as RenderResult,
        StellarLayer as StellarLayer,
        TransferFunction as TransferFunction,
        VolumeSequence as VolumeSequence,
        VoronoiVolume as VoronoiVolume,
    )
    from pynbodyext.util.camera import Camera as Camera

    from ._orbit_panels import (
        orbit_distribution as orbit_distribution,
        orbit_family_panels as orbit_family_panels,
        orbit_panels as orbit_panels,
        orbit_sensitivity as orbit_sensitivity,
    )
    from ._panels import (
        PanelGrid as PanelGrid,
        Partition as Partition,
        RayLink as RayLink,
        panels as panels,
        partition as partition,
    )
    from ._stellar_overview import stellar_overview as stellar_overview
    from ._stellar_panels import stellar_joint as stellar_joint, stellar_panels as stellar_panels
    from .browser import TileBrowser as TileBrowser
    from .colors import Bivariate as Bivariate, bivariate as bivariate, color_limits as color_limits
    from .diagnostics import (
        MeshSlice as MeshSlice,
        RayProfile as RayProfile,
        mesh_slice as mesh_slice,
        mesh_slices as mesh_slices,
        ray_profile as ray_profile,
    )
    from .effects import hdr_rgb as hdr_rgb, particle_preview as particle_preview, surface_rgb as surface_rgb
    from .grid_io import write_grid as write_grid
    from .images import image as image
    from .interactive import (
        CameraLink as CameraLink,
        Explorer as Explorer,
        explore as explore,
        link as link,
        replay as replay,
    )
    from .interactive.particle_viewer import ParticleViewer as ParticleViewer, explore_particles as explore_particles
    from .layers import Panel as Panel
    from .leaves import LeafVolume as LeafVolume
    from .motion import ParticleMotion as ParticleMotion
    from .particle_remote import RemoteParticles as RemoteParticles, serve_particles as serve_particles
    from .particle_scene import ParticleScene as ParticleScene, particles as particles
    from .response import TransferProfile as TransferProfile, transfer_profile as transfer_profile
    from .rigs import cubemap as cubemap, stereo as stereo, write_frames as write_frames
    from .sampling import SpatialIndex as SpatialIndex
    from .scenes import (
        Scene as Scene,
        grid as grid,
        interpolate as interpolate,
        observe_timeline as observe_timeline,
        prepare_mesh as prepare_mesh,
        resample as resample,
        scene as scene,
    )
    from .stellar import stellar_maps as stellar_maps, stellar_rgb as stellar_rgb
    from .storage import HDF5Storage as HDF5Storage, load as load
    from .surfaces import Surface as Surface, first_surface as first_surface
    from .tiles import (
        TileProgress as TileProgress,
        TileWindow as TileWindow,
        read_tiles as read_tiles,
        write_tiles as write_tiles,
    )
    from .tracking import GalaxyTrack as GalaxyTrack
    from .xray import XRayMaps as XRayMaps, xray_maps as xray_maps


def __getattr__(name: str) -> Any:
    """Resolve only the defining module of the requested public name."""
    return _lazy_export(globals(), _VIZ, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _VIZ.keys())


# The trusted lazy routes come from the type imports above.
__all__ = list(_VIZ)
