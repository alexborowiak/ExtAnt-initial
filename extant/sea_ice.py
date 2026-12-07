"""The sea ice's own names, numbers and the zones against the temperature, shared by notebooks 00_sea_ice_processing,
calc_04b, plot_sea_ice_temp_comparison and the plot notebooks that compare the sea ice with the temperature.

The ice edge as one number is an *equivalent latitude* (Eisenman, 2010; Bracegirdle et al., 2018, 2024): the latitude
the edge would be at if the sea ice and the continent it surrounds were a cap round the pole. The area of the Earth south of latitude
phi is

    A(phi) = 2 pi R^2 (1 + sin phi)          (``cap_area``)

so the equivalent latitude is the phi for which A(phi) equals the sea-ice extent plus the area of the continent. The
extent is the ocean of the cells with at least 15% ice, and the continent the land south of 60 degrees S. Notebook
00_sea_ice_processing puts the sea ice on the 2.5 degree grid (section *How to Regrid* works ``cell_area`` through), and calc_04b
(section *Seasonal Means, Extent and Ice Edge*) works out the extent and the edge, and saves both.
"""

import numpy as np
import xarray as xr

from extant import config
from extant.utils import datatree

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


def final_extent(extents_tree):
    """For the change in extent: each experiment's ensemble-mean extent over its final config.WINDOW years.

    Args:
        extents_tree (xr.DataTree): each member's seasonal extent (km²), /<model>/<experiment>, as calc_04b saves it
            (extent.zarr)

    Returns:
        xr.DataArray: the extent (km²) on (model, experiment, season)
    """
    final_years_tree = extents_tree.isel(year=slice(-config.WINDOW, None))
    final_mean_tree = final_years_tree.mean(['member', 'year'])

    final_ds = datatree.tree_to_dataset(final_mean_tree, dims=['model', 'experiment'])
    final_extent_da = final_ds['extent']

    return final_extent_da


def zones(climatology_da):
    """For the sea ice against the temperature: each cell's zone (the numbers of ``ZONES``), comparing each
    experiment's final-years concentration with hist-nat's.

    A cell is open water in both (0), ice (at least config.ICE_THRESHOLD %) in both (1), ice in hist-nat only, i.e.
    lost (2), ice in the experiment only, i.e. gained (3), or the continent (4: the land south of 60°S). E.g. 40% in
    hist-nat and 5% in hist-GHG: 2, ice lost.

    Args:
        climatology_da (xr.DataArray): the ensemble-mean concentration (%) over the final years, on (model,
            experiment, season, lat, lon), hist-nat among the experiments

    Returns:
        xr.DataArray: each cell's zone, every experiment in config.FORCED_EXPERIMENTS; NaN on the land north of 60°S
        (South America, the islands) and where a model lacks hist-nat or the experiment
    """
    hist_nat_da = climatology_da.sel(experiment='hist-nat')
    experiments_da = climatology_da.reindex(experiment=config.FORCED_EXPERIMENTS)

    #(c): Where hist-nat's final years have ice, and where each experiment's do
    hist_nat_ice_da = hist_nat_da >= config.ICE_THRESHOLD
    experiment_ice_da = experiments_da >= config.ICE_THRESHOLD

    #(c): The ocean's zones: 1 ice in both, 2 lost, 3 gained, 0 open water in both
    ice_both_da = hist_nat_ice_da & experiment_ice_da
    ice_lost_da = hist_nat_ice_da & ~experiment_ice_da
    ice_gained_da = ~hist_nat_ice_da & experiment_ice_da
    ocean_zones_da = 1 * ice_both_da + 2 * ice_lost_da + 3 * ice_gained_da

    #(c): Land: no concentration in hist-nat. The continent, zone 4: the land south of 60°S
    land_da = hist_nat_da.isnull()
    continent_da = land_da & (land_da['lat'] <= -60)
    all_zones_da = xr.where(continent_da, 4, ocean_zones_da)

    #(c): The models with hist-nat, and with each experiment (a zone needs both)
    has_hist_nat_da = hist_nat_da.notnull().any(['lat', 'lon'])
    has_experiment_da = experiments_da.notnull().any(['lat', 'lon'])

    zones_da = all_zones_da.where((continent_da | ~land_da) & has_hist_nat_da & has_experiment_da)

    return zones_da


def zone_means(tas_change_ds, zones_da):
    """For the sea ice against the temperature: each temperature change averaged over each zone, weighted by the
    cells' areas. E.g. CanESM5's mean change in hist-GHG in JJA, averaged over its 'ice lost' cells.

    Args:
        tas_change_ds (xr.Dataset): the temperature changes on (model, experiment, season, lat, lon)
        zones_da (xr.DataArray): each cell's zone, from ``zones``

    Returns:
        xr.Dataset: each change on (model, experiment, season, zone), the zones named as in ``ZONES``
    """
    #(c): One True/False map per zone, along a zone dim named as in ZONES
    zone_numbers_da = xr.DataArray(np.arange(len(ZONES)), dims='zone', coords={'zone': list(ZONES)})
    zone_masks_da = zones_da == zone_numbers_da

    #(c): The temperature changes and the zones on the models and cells they share
    tas_shared_ds, masks_shared_da = xr.align(tas_change_ds, zone_masks_da, join='inner')

    #(c): The weights: each 2.5° cell's area in its zone, 0 outside it
    areas_da = cell_area(masks_shared_da['lat'], masks_shared_da['lon'], 2.5)
    weights_da = masks_shared_da * areas_da

    means_ds = tas_shared_ds.weighted(weights_da).mean(['lat', 'lon'])

    return means_ds
