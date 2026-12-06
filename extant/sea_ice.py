"""The sea ice's own names and numbers, shared by notebooks calc_04a, calc_04b and plot_sea_ice_temp_comparison
(which work everything out, step by step) and the figures that draw what they save.

The ice edge as one number is an *equivalent latitude* (Eisenman, 2010; Bracegirdle et al., 2018, 2024): the latitude
the edge would be at if the sea ice and the continent it surrounds were a cap round the pole. The area of the Earth south of latitude
phi is

    A(phi) = 2 pi R^2 (1 + sin phi)          (``cap_area``)

so the equivalent latitude is the phi for which A(phi) equals the sea-ice extent plus the area of the continent. The
extent is the ocean of the cells with at least 15% ice, and the continent the land south of 60 degrees S. Notebook
calc_04a puts the sea ice on the 2.5 degree grid (section *How to Regrid* works ``cell_area`` through), and calc_04b
(section *Seasonal Means, Extent and Ice Edge*) works out the extent and the edge, and saves both.
"""

import numpy as np
import xarray as xr

#(t): Mean radius of the Earth (km); areas are in km²
EARTH_RADIUS = 6371.0


def cell_area(lat_da, lon_da, spacing):
    """For the regridding, the extent's continent and the zones' areas: each cell's area on a regular latitude-longitude
    grid, R² Δλ (sin φ_north − sin φ_south), its edges half a spacing either side of its centre.

    Args:
        lat_da, lon_da (xr.DataArray): the cells' centres (degrees), 1-D
        spacing (float): the grid's spacing (degrees): 2.5 for the temperature's grid, 0.25 for ERA5's

    Returns:
        xr.DataArray: each cell's area (km²) on (lat, lon). E.g. the 2.5° cell centred on 62.5°S: 35,680 km²
    """
    #(c): The northern and southern edges (none beyond a pole). In float64: ERA5's latitudes are float32, too coarse
    #(c): for the difference of two sines 0.25° apart
    north_da = np.deg2rad(np.minimum(lat_da.astype('float64') + spacing / 2, 90))
    south_da = np.deg2rad(np.maximum(lat_da.astype('float64') - spacing / 2, -90))

    #(c): The same at every longitude
    area_da = EARTH_RADIUS ** 2 * np.deg2rad(spacing) * (np.sin(north_da) - np.sin(south_da)) * xr.ones_like(lon_da)

    return area_da


def cap_area(lat):
    """Area (km²) of the Earth south of ``lat`` (degrees): 2πR²(1 + sin φ)."""
    return 2 * np.pi * EARTH_RADIUS ** 2 * (1 + np.sin(np.deg2rad(lat)))


#(t): The zones a cell can be in, comparing an experiment's final years with hist-nat's: open water in both, ice (at
#(t): least config.ICE_THRESHOLD %) in both, ice in hist-nat only (lost), in the experiment only (gained), or the
#(t): continent
ZONES = ("open water", "ice in both", "ice lost", "ice gained", "continent")
