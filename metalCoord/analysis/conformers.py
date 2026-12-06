"""Helpers for altloc conformer sites.

This module imports nothing from ``metalCoord.analysis``, so every analysis
module can use it without creating an import cycle.
"""

SITE_KEY_FIELDS = (
    "chain",
    "residue",
    "sequence",
    "icode",
    "altloc",
    "metal",
    "metalElement",
)


def site_key(site: dict) -> tuple:
    """
    Build the hashable key that identifies a metal site dictionary.

    The site fields are those written by ``MetalStats.to_metal_dict()``. The
    ``conformers`` list becomes a tuple, so the key can be used in a dict.

    Args:
        site (dict): The metal site dictionary.

    Returns:
        tuple: The site key.
    """
    return tuple(site.get(k) for k in SITE_KEY_FIELDS) + (
        tuple(site.get("conformers") or ()),
    )


def site_rank(weight, mean_occ, mean_b, conformers=()):
    """
    Sort key for choosing one site among several; smaller is better.

    The site with the highest conformer weight wins. Ties are broken by the
    higher mean occupancy, then the lower mean B-factor, then letter order.

    Args:
        weight (float): Conformer weight of the site.
        mean_occ (float): Mean occupancy of the site atoms.
        mean_b (float): Mean B-factor of the site atoms.
        conformers (iterable): Altloc letters the site was built for.

    Returns:
        tuple: The sort key.
    """
    return (-weight, -mean_occ, mean_b, tuple(conformers))
