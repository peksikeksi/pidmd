"""
Physics-informed Dynamic Mode Decomposition (piDMD)

A Python implementation of physics-informed dynamic mode decomposition
that incorporates prior physical knowledge into data-driven modeling.

Main function:
    pidmd: Compute physics-informed DMD with various matrix manifold constraints

References:
    [1] Physics-informed dynamic mode decomposition (piDMD)
        Peter J. Baddoo, Benjamin Herrmann, Beverley J. McKeon, 
        Nathan J. Kutz & Steven L. Brunton, arXiv:2112.04307
"""

from .core import pidmd

__version__ = '1.0.0'
__author__ = 'Peter J. Baddoo (MATLAB), Converted to Python'
__all__ = ['pidmd']

