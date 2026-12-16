"""Run every notebook on the sample data, in order, and report the cells that fail.

    python tests/run_notebooks.py [notebook ...] [--trials N] [--keep]

The sections that need JASMIN (the cluster, the raw-data conversion, the
full-data opening sections) are skipped: those named in ``JASMIN_SECTIONS``, by
notebook, and any whose heading still says (JASMIN). So the notebooks run on the
sample in tests/data instead; ensemble_size and wasserstein_metric, which have no
sample section, are skipped whole (``JASMIN_NOTEBOOKS``). IPython magics, shell
lines and help lines (``pr.thresholds?``) are dropped, and
``USE_SAMPLE_DATA = False`` becomes True, so each notebook opens its sample.
What is opened has its text coordinates (model, season, ...) as Python objects,
as JASMIN's libraries read them: a plot with one on an axis fails there, so it
fails here too (``read_text_as_on_jasmin``).
Everything the notebooks save goes to a
temporary folder: the scratch folder they write out as a plain path is replaced
by a temporary scratch folder, ``src.paths``' SCRATCH_DIR and EXTANT_DIR (where
the results are moved) by temporary ones, and this repository's figures folder
(``Path('../figures')``) by a temporary figures folder. So the plot_ and
fingerprinting_02 notebooks read what the calc_ and fingerprinting_01 ones saved,
just as they do on JASMIN. The notebooks run in the order of their names, which
is that order: 00_sea_ice_processing, calc_01 to calc_04b, ensemble_size,
fingerprinting_01 and _02, then plot_01a to plot_06 and plot_sea_ice_temp_comparison. Cells run in order in one namespace per notebook, as in
Jupyter, from the notebooks folder; a failing cell is reported and the run
carries on. Resampling cells use at most ``--trials`` trials (default 500), and
figures are drawn and closed. The whole run takes a few minutes.

Exits with 1 if any cell failed.
"""

import argparse
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import xarray  # noqa: E402, F401  (imported before the stand-ins below, which it checks for)

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = REPO / "notebooks"

#(t): A heading with this in it marks a section that needs the data or the cluster on JASMIN
JASMIN = "(JASMIN)"

#(t): The sections that need JASMIN, by notebook (headings no longer say so): the cluster, the raw data and the
#(t): full-data opening sections, calc_01's conversion, test sample and SAM index, calc_03's stations (their files are on
#(t): JASMIN only) and what is worked out from them, and the year-to-year correlation (which needs the full seasonal
#(t): temperature), worked out and drawn in plot_02 and plot_03c
JASMIN_SECTIONS = {
    "calc_01_process_data": {"Dask Cluster", "LESFMIP Files to Monthly Stores",
                             "Regridding Target (LESFMIP target grid)", "ERA5 Hourly Files to Monthly Means",
                             "Other Products (easier)", "Full data", "Save", "Test Sample", "SAM Index"},
    "calc_02a_width_change": {"Dask Cluster", "Full data"},
    "calc_02b_mean_change": {"Dask Cluster", "Full data"},
    "calc_02c_probability_ratios": {"Dask Cluster", "Full data"},
    "calc_03_obs_evaluation": {"Full data", "Stations", "Moment Tests at the Stations",
                               "Signal, Noise and S/N of the Observations"},
    "calc_03a_era5_moment_test": {"Full data"},
    "calc_03b_era5_rank_histograms": {"Full data"},
    "calc_03c_observed_change": {"Dask Cluster", "Full data"},
    "00_sea_ice_processing": {"Dask cluster", "Daily values to monthly means", "What is on CEDA",
                              "Example processing", "Processing full data and saving"},
    "calc_04b_sea_ice_analysis": {"Dask cluster", "Full data"},
    "plot_sea_ice_temp_comparison": {"Full data"},
    "fingerprinting_01_calculations": {"Full data"},
    "fingerprinting_02_figures": {"Full data"},
    "plot_01a_era5_distributions_and_plumes": {"Full data"},
    "plot_01b_era5_point_tests": {"Full data"},
    "plot_01c_era5_maps": {"Full data"},
    "plot_02_sea_ice": {"Full data", "Year-to-year correlation"},
    "plot_03a_mean_and_signal_to_noise": {"Full data"},
    "plot_03b_quantiles_and_width": {"Full data"},
    "plot_03c_distribution_additivity_sea_ice": {"Full data", "Year-to-year correlation"},
    "plot_03d_probability_ratios": {"Full data"},
    "plot_04_slides": {"Full data"},
    "plot_05_paper": {"Full data"},
    "plot_06_figure_candidates": {"Full data"},
    #(c): its two delete steps are never run here, whatever their switches say, nor is the section that changes the
    #(c): full data's stores in place; the listing is
    "00_delete_unneeded_variables": {"Bring the Stores Up to Date", "Delete the Variables in Neither List",
                                     "Delete the Intermediary Variables"},
}

#(t): Notebooks that need JASMIN throughout: ensemble_size opens the full seasonal store from its first cells, with no
#(t): sample section; nor has wasserstein_metric, as the sample's 3×3 grid cells are all in one of its regions
JASMIN_NOTEBOOKS = {"ensemble_size", "wasserstein_metric"}

#(t): IPython's help on a name, e.g. ``pr.thresholds?`` (or ``??`` for its source): a line of its own
HELP_LINE = re.compile(r"\s*[\w.]+\?{1,2}\s*")

#(t): The scratch folder on JASMIN as the notebooks write it out; here it is EXTANT_SCRATCH
JASMIN_SCRATCH = "Path('/work/scratch-pw4/aborow/ExtAnt')"
#(t): This repository's figures folder, as notebooks plot_04 to plot_06 write it out (from the notebooks folder); here it is
#(t): EXTANT_FIGURES, so a test run never writes into the repository
REPO_FIGURES = "Path('../figures')"

#(t): Resampling settings in the notebooks, and what they become here
#(c): (the hist-nat bootstrap's, config.N_TRIALS, is capped in main)
TRIAL_CAPS = {"n_trials=10_000": "n_trials={}", "N_PERMUTATIONS = 5000": "N_PERMUTATIONS = {}",
              "PR_TRIALS = 1000": "PR_TRIALS = {}", "N_MONTE_CARLO = 1000": "N_MONTE_CARLO = {}"}


def object_text_coordinates(ds):
    """A Dataset with its text coordinates as Python objects (dtype object), the way JASMIN's libraries read them.

    Example: season, read here as text ('<U3'), becomes object; lat and year are left as they are.
    """
    #(c): every coordinate is given back, in its order: assign_coords moves what it is given to the end
    coords = {name: (ds[name].astype(object) if ds[name].dtype.kind in "UT" else ds[name]) for name in ds.coords}
    return ds.assign_coords(coords)


def read_text_as_on_jasmin():
    """Make xr.open_zarr, open_dataset, open_dataarray and open_datatree hand back text coordinates as objects.

    JASMIN's xarray reads a store's text coordinates (model, experiment, season, statistic, ...) as Python objects,
    and its ``.plot`` refuses one on an axis: "Plotting requires coordinates to be numeric, boolean, or dates". This
    environment's reads them as text, which plots, so such a cell (``.plot(x='season', y='model')`` on what was
    just opened) passed here and failed there. With this, it fails here too. ``datatree.tree_to_dataset`` turns the
    names back into text, so what went through it plots in both places.
    """
    real_open_zarr = xarray.open_zarr
    real_open_dataset = xarray.open_dataset
    real_open_dataarray = xarray.open_dataarray
    real_open_datatree = xarray.open_datatree

    def open_zarr(*args, **kwargs):
        return object_text_coordinates(real_open_zarr(*args, **kwargs))

    def open_dataset(*args, **kwargs):
        return object_text_coordinates(real_open_dataset(*args, **kwargs))

    def open_dataarray(*args, **kwargs):
        da = real_open_dataarray(*args, **kwargs)
        coords = {name: (da[name].astype(object) if da[name].dtype.kind in "UT" else da[name]) for name in da.coords}
        return da.assign_coords(coords)

    def open_datatree(*args, **kwargs):
        tree = real_open_datatree(*args, **kwargs)
        return xarray.DataTree.from_dict({node.path: object_text_coordinates(node.to_dataset(inherit=False))
                                          for node in tree.subtree})

    xarray.open_zarr = open_zarr
    xarray.open_dataset = open_dataset
    xarray.open_dataarray = open_dataarray
    xarray.open_datatree = open_datatree


def stand_in_modules():
    """Empty modules for the JASMIN-only imports that are not installed here, and ipywidgets' sliders (calc_04b)."""
    #(c): geopandas reads the IMBIE basins' shapefile (extant.region_shape_files): with the stand-in the module
    #(c): imports
    missing = [name for name in ("nc_time_axis", "zarr", "distributed", "dask_gateway", "geopandas")
               if importlib.util.find_spec(name) is None]
    for name in missing:
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None)
        module.__version__ = "not installed"
        sys.modules[name] = module
    if "distributed" in missing:
        #(c): Without a cluster, persisted data is already computed, so there is nothing to wait for
        stub = types.ModuleType("dask.distributed")
        stub.wait = lambda *args, **kwargs: None
        sys.modules["dask.distributed"] = stub
    if importlib.util.find_spec("ipywidgets") is None:
        #(c): A slider is its first value, and ``@interact(i=IntSlider(...))`` draws the figure once, at that value
        widgets = types.ModuleType("ipywidgets")
        widgets.IntSlider = lambda value=0, *args, **kwargs: value

        def interact(**sliders):
            def draw_once(function):
                function(**sliders)
                return function
            return draw_once

        widgets.interact = interact
        sys.modules["ipywidgets"] = widgets


def code_cells(notebook):
    """Yield (index, headings, source) for each code cell, with the markdown headings it sits under."""
    headings = {}
    for index, cell in enumerate(notebook["cells"]):
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            for line in source.splitlines():
                level = len(line) - len(line.lstrip("#"))
                if 0 < level <= 6 and line[level:level + 1] == " ":
                    headings = {k: v for k, v in headings.items() if k < level}
                    headings[level] = line[level:].strip()
        elif cell["cell_type"] == "code":
            yield index, [headings[k] for k in sorted(headings)], source


def needs_jasmin(name, headings):
    """Whether a cell needs JASMIN: one of its headings says (JASMIN), or is one of ``JASMIN_SECTIONS[name]``.

    Args:
        name (str): The notebook's name, e.g. 'calc_04b_sea_ice_analysis'.
        headings (list[str]): The headings the cell sits under, outermost first.

    Example: in calc_04b's "Opening Data", a cell in "Full data" needs JASMIN, one in "Sample data" does not.
    """
    sections = JASMIN_SECTIONS.get(name, set())
    return any(JASMIN in heading or heading in sections for heading in headings)


def prepare(source, trials):
    """Drop IPython magics, shell lines and help lines, open the sample (USE_SAMPLE_DATA), point the JASMIN scratch
    folder at EXTANT_SCRATCH, and cap the number of resampling trials."""
    lines = [line for line in source.splitlines()
             if not line.lstrip().startswith(("%", "!")) and not HELP_LINE.fullmatch(line)]
    source = "\n".join(lines)
    #(c): every notebook's switch for its Sample data cell is False, for a Run All on JASMIN; here the sample runs
    source = source.replace("USE_SAMPLE_DATA = False", "USE_SAMPLE_DATA = True")
    source = source.replace(JASMIN_SCRATCH, f"Path(r'{os.environ['EXTANT_SCRATCH']}')")
    source = source.replace(REPO_FIGURES, f"Path(r'{os.environ['EXTANT_FIGURES']}')")
    if importlib.util.find_spec("IPython") is None:
        source = source.replace("from IPython.display import display", "display = print")
    for big, small in TRIAL_CAPS.items():
        source = source.replace(big, small.format(trials))
    return source


def hide_shapefile():
    """Without geopandas the IMBIE basins' shapefile can't be read, so here it counts as missing even where there is
    a copy: a notebook that checks for it before making its regions (plot_06) leaves them out. Done before every
    notebook, as one that reloads extant.region_shape_files (calc_03c) brings the real path back."""
    geopandas = sys.modules.get("geopandas")
    if getattr(geopandas, "__version__", None) == "not installed":
        from extant import region_shape_files
        region_shape_files.IMBIE_SHP = str(Path(os.environ["EXTANT_SCRATCH"]) / "shapefiles" / "Basins_IMBIE.shp")


def run(path, trials):
    """Run one notebook's cells; return the failures."""
    if path.stem in JASMIN_NOTEBOOKS:
        print("  skipped: needs the data on JASMIN throughout (no sample section)", flush=True)
        return []
    hide_shapefile()
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    failures = []
    for index, headings, source in code_cells(notebook):
        if needs_jasmin(path.stem, headings):
            continue
        start = time.time()
        try:
            exec(compile(prepare(source, trials), f"<{path.stem} cell {index}>", "exec"), namespace)
            status = "ok"
        except Exception as error:  # noqa: BLE001  (report every failing cell, then carry on)
            if isinstance(error, ImportError) and "nc-time-axis" in str(error):
                #(c): Plots against cftime dates need nc-time-axis, which JASMIN has and this environment does not
                status = "skipped: plotting cftime dates needs nc-time-axis (on JASMIN)"
            else:
                status = f"FAILED {type(error).__name__}: {str(error)[:200]}"
                failures.append((path.stem, index, source, traceback.format_exc()))
        plt.close("all")
        print(f"  [{index:3d}] {(headings[-1] if headings else '')[:40]:40s} {time.time() - start:6.1f}s  {status}",
              flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("notebooks", nargs="*", type=Path, help="notebooks to run (default: all, in order)")
    parser.add_argument("--trials", type=int, default=500, help="most resampling trials per test")
    parser.add_argument("--keep", action="store_true", help="keep the temporary output folder and print it")
    args = parser.parse_args()
    #(c): The cells print °C, ✓ and the like; Windows' console encoding can't, so print UTF-8
    sys.stdout.reconfigure(encoding="utf-8")

    output = Path(tempfile.mkdtemp(prefix="extant_notebooks_"))
    for variable in ("EXTANT_SCRATCH", "EXTANT_WORKSPACE", "EXTANT_FIGURES"):
        os.environ[variable] = str(output / variable.split("_")[1].lower())
    sys.path[:0] = [str(REPO)]
    stand_in_modules()
    read_text_as_on_jasmin()
    #(c): The notebooks that take the scratch folder from src.paths get the temporary one too, and a temporary extant
    #(c): workspace, where the calc_ notebooks move their results and every notebook opens them
    import src.paths
    src.paths.SCRATCH_DIR = Path(os.environ["EXTANT_SCRATCH"])
    src.paths.EXTANT_DIR = Path(os.environ["EXTANT_WORKSPACE"])
    #(c): The hist-nat bootstrap's trials, which the notebooks take from config
    from extant import config
    config.N_TRIALS = min(config.N_TRIALS, args.trials)

    if args.notebooks:
        notebooks = [p.resolve() for p in args.notebooks]
    else:
        #(c): In the order of their names: every calc_ notebook before the plot_ ones that read what it saved
        notebooks = sorted(NOTEBOOKS.glob("*.ipynb"), key=lambda path: (path.stem.startswith("plot_"), path.name))
    #(c): The notebooks put '..' on the path, relative to the notebooks folder
    os.chdir(NOTEBOOKS)
    failures = []
    for path in notebooks:
        print(f"\n{path.name}", flush=True)
        failures += run(path, args.trials)

    for name, index, source, trace in failures:
        print(f"\n----- {name} cell {index} -----\n{source[:800]}\n{trace[-3000:]}")
    print(f"\n{len(failures)} failing cell(s)" + (f"; outputs in {output}" if args.keep else ""))
    if not args.keep:
        shutil.rmtree(output, ignore_errors=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
