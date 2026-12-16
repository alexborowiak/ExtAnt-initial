"""Checks of utils/datatree on a small tree in which one model did not run every experiment."""

import numpy as np
import pytest
import xarray as xr

from extant.utils import datatree

LAT = np.array([-80.0, -70.0])


def _members(n, value):
    return xr.Dataset({"tas": (("member", "lat"), np.full((n, LAT.size), value))},
                      coords={"member": np.arange(n), "lat": LAT})


@pytest.fixture(scope="module")
def tree():
    """Model A ran three experiments, model B only two (no hist-GHG)."""
    return xr.DataTree.from_dict({
        "A/hist-nat": _members(3, 0.0), "A/historical": _members(3, 2.0), "A/hist-GHG": _members(3, 3.0),
        "B/hist-nat": _members(2, 0.0), "B/historical": _members(2, 1.0),
    })


def _paths(result_tree):
    return sorted(node.relative_to(result_tree) for node in result_tree.leaves)


def test_a_model_without_an_experiment_is_nan_in_the_dataset_and_has_no_node_in_the_tree(tree):
    mean_ds = datatree.reduce_to_dataset(tree, lambda ds: ds.mean("member"))
    #(c): Side by side, B's hist-GHG is NaN: nothing says whether it is missing or broken
    assert np.isnan(mean_ds["tas"].sel(model="B", experiment="hist-GHG")).all()

    mean_tree = datatree.dataset_to_tree(mean_ds, like=tree)
    assert _paths(mean_tree) == ["A/hist-GHG", "A/hist-nat", "A/historical", "B/hist-nat", "B/historical"]
    assert float(mean_tree["A/hist-GHG"]["tas"].sel(lat=-80.0)) == 3.0
    #(c): The node is one model's experiment: model and experiment are its path, not its coordinates
    assert set(mean_tree["A/historical"].dims) == {"lat"}


def test_the_tree_goes_back_to_the_dataset(tree):
    mean_ds = datatree.reduce_to_dataset(tree, lambda ds: ds.mean("member"))
    back_ds = datatree.tree_to_dataset(datatree.dataset_to_tree(mean_ds, like=tree), dims=["model", "experiment"])
    xr.testing.assert_identical(back_ds.transpose(*mean_ds["tas"].dims), mean_ds)


def test_a_result_of_the_forced_experiments_alone_has_no_hist_nat_node(tree):
    mean_ds = datatree.reduce_to_dataset(tree, lambda ds: ds.mean("member"))
    #(c): The change against hist-nat, with hist-nat's own mean beside it on (model, lat): no experiment dim
    change_ds = xr.Dataset({"mean_change": (mean_ds["tas"] - mean_ds["tas"].sel(experiment="hist-nat", drop=True)),
                            "hist_nat_mean": mean_ds["tas"].sel(experiment="hist-nat", drop=True)})
    change_ds = change_ds.drop_sel(experiment="hist-nat")

    change_tree = datatree.dataset_to_tree(change_ds, like=tree)
    assert _paths(change_tree) == ["A/hist-GHG", "A/historical", "B/historical"]
    #(c): Each node holds its experiment's change and the hist-nat mean it was measured from
    assert float(change_tree["B/historical"]["mean_change"].sel(lat=-70.0)) == 1.0
    assert float(change_tree["B/historical"]["hist_nat_mean"].sel(lat=-70.0)) == 0.0


def test_a_model_left_out_of_the_result_has_no_node(tree):
    mean_ds = datatree.reduce_to_dataset(tree, lambda ds: ds.mean("member")).sel(model=["A"])
    assert _paths(datatree.dataset_to_tree(mean_ds, like=tree)) == ["A/hist-GHG", "A/hist-nat", "A/historical"]


def test_merged_trees_keep_each_node_to_what_was_made_for_it(tree):
    mean_ds = datatree.reduce_to_dataset(tree, lambda ds: ds.mean("member"))
    change_ds = (mean_ds - mean_ds.sel(experiment="hist-nat", drop=True)).rename(tas="change")
    change_ds = change_ds.drop_sel(experiment="hist-nat")

    mean_tree = datatree.dataset_to_tree(mean_ds, like=tree)
    change_tree = datatree.dataset_to_tree(change_ds, like=tree)
    merged_tree = datatree.merge_trees(mean_tree, change_tree)

    assert _paths(merged_tree) == ["A/hist-GHG", "A/hist-nat", "A/historical", "B/hist-nat", "B/historical"]
    assert set(merged_tree["A/historical"].data_vars) == {"tas", "change"}
    #(c): hist-nat has a mean and no change against itself
    assert set(merged_tree["A/hist-nat"].data_vars) == {"tas"}
    assert float(merged_tree["B/historical"]["change"].sel(lat=-80.0)) == 1.0


def test_true_false_variables_stay_true_false_where_a_node_is_missing(tree):
    flag_tree = tree.map_over_datasets(datatree.skip_empty(lambda ds: (ds.mean("member") > 0.5).rename(tas="warm")))
    flag_ds = datatree.tree_to_dataset(flag_tree, dims=["model", "experiment"])

    assert flag_ds["warm"].dtype == bool
    #(c): B did not run hist-GHG: False there, so ~warm and warm & other still work
    assert not bool(flag_ds["warm"].sel(model="B", experiment="hist-GHG").any())
    assert bool(flag_ds["warm"].sel(model="B", experiment="historical").all())
    assert (~flag_ds["warm"]).dtype == bool
