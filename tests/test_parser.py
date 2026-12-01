import pytest

from prompted_baseline import parse
from yelp_metrics import parse_stars


@pytest.mark.parametrize("reply,stars", [
    ("3", 3), (" 4\n", 4), ("5 stars", 5), ("Rating: 2", 2), ("", None), ("six", None),
    ("0", None), ("7", None), ("0 then 3", 3), ("1", 1),
])
def test_parse_stars(reply, stars):
    assert parse_stars(reply) == stars


def test_parse_returns_label_or_minus_one():
    assert parse("3") == 2
    assert parse("five") == -1
