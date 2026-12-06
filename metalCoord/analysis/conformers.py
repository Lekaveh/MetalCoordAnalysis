"""Helpers for altloc conformer sites.

This module imports nothing from ``metalCoord.analysis``, so every analysis
module can use it without creating an import cycle.
"""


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
