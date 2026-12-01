import pytest

from yelp_data import label_to_stars, stars_to_label


@pytest.mark.parametrize("label,stars", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])
def test_label_star_mapping(label, stars):
    assert label_to_stars(label) == stars
    assert stars_to_label(stars) == label
