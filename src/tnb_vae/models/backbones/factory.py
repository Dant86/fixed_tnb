"""Construct backbone modules from descriptors."""

from tnb_vae.models.backbones import shallow_mlp

type BackboneDescriptor = shallow_mlp.ShallowMLPDescriptor


def build_backbone(descriptor: BackboneDescriptor) -> shallow_mlp.ShallowMLPBackbone:
    """Construct a fresh backbone from a supported descriptor.

    Args:
        descriptor: Architecture and dimensions to construct.

    Returns:
        A newly initialized backbone.

    Raises:
        TypeError: If the descriptor type is unsupported.
    """
    if isinstance(descriptor, shallow_mlp.ShallowMLPDescriptor):
        return shallow_mlp.ShallowMLPBackbone(descriptor)
    raise TypeError(f"Unsupported backbone descriptor: {type(descriptor).__name__}")
