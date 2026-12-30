import pytest

from src.cell_fate import CellFateMap, classify_description


@pytest.mark.parametrize(
    "description, fate",
    [
        ("Ventral cord motor neurons, innervate dorsal muscles", "neuron"),
        ("Amphid finger cell, neuron associated with amphid sheath", "neuron"),
        ("Neuron, process runs along excretory canal and into ring", "neuron"),
        ("Pharyngeal motorneurons", "pharynx"),
        ("Amphid sheath", "glia"),
        ("Embryonic body wall muscle", "muscle"),
        ("Postembryonic blast cells for ventral cord motorneurons, ventral hypodermis", "hypodermis"),
    ],
)
def test_classify_description(description, fate):
    assert classify_description(description) == fate


def test_neurons_in_the_reference_table():
    fates = CellFateMap.from_reference().leaf_fate

    assert fates["ABalpppapav"] == "neuron"  # AFDL
    assert fates["ABprppapaap"] == "neuron"  # DA1
