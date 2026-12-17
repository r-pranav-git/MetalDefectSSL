"""EAMSC-BS: edge-aware multiscale curvature and B-spline features."""
from .features import (FEATURE_NAMES, GROUP_SLICES, eamsc_bs, edge_features, gray_read,
                       original_bspline, proposed_blocks)

__all__ = ['FEATURE_NAMES', 'GROUP_SLICES', 'eamsc_bs', 'edge_features', 'gray_read',
           'original_bspline', 'proposed_blocks']
