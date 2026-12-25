"""Declare trusted host, extension and node factory owners without importing them."""

_POST_GROUPS = {
    "value": "posts",
    "field": "field_posts",
    "image": "image_posts",
    "profile": "profile_posts",
    "volume": "volume_posts",
}
_GROUPS = (*_POST_GROUPS.values(), "bin_derived")
_BINS = "pynbodyext.calculate.bins."
_HOSTS = {"image": "images", "profile": "profiles", "volume": "volumes"}
_ADAPTERS = {
    "value.as_image": "images",
    "value.projection_image": "images",
    "value.as_profile": "profiles",
    "value.bin_columns": "archive",
    "value.as_volume": "volumes",
    "value.volume_plan": "volumes",
    "value.voronoi_project": "volumes",
    "value.voronoi_resample": "volumes",
    "value.voronoi_resample_fields": "volumes",
    "value.observation_image": "observations",
    "value.observe": "observations",
}
_BIN_FACTORIES = {
    "encode_field": "archive",
    "saved_bins": "archive",
    "image_v1": "_visual_values",
    "multiband_v1": "volumes",
    "volume_type": "volumes",
    **dict.fromkeys(
        ("camera_v1", "view_v1", "transfer_v1", "camera_path_v1", "render_frame_v1", "evolution_frame_v1"),
        "_visual_values",
    ),
}
_CALCULATOR_LAYER = "pynbodyext.calculate.nodes.serde"
_FACTORIES = {
    **{key: _BINS + owner for key, owner in _BIN_FACTORIES.items()},
    "pipeline": "pynbodyext.calculate.nodes.pipeline",
    "chain_transforms": "pynbodyext.calculate.nodes.transforms",
    "column_coverage": "pynbodyext.calculate.bins",
}
