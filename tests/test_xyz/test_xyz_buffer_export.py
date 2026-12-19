"""Round-trip the public text exporters with in-memory and path destinations."""

import io

import pandas as pd
import pytest

import xtgeo


@pytest.mark.parametrize("obj_type", ["points", "polygons"])
@pytest.mark.parametrize("fformat", ["xyz", "csv"])
@pytest.mark.parametrize("stream_type", [io.StringIO, io.BytesIO])
def test_export_xyz_or_csv_to_stream(tmp_path, obj_type, fformat, stream_type):
    """Check that stream round-trips match path exports and leave the source intact."""
    frame = pd.DataFrame(
        {
            "X_UTME": [110.25, 115.25, 130.75, 131.75],
            "Y_UTMN": [220.5, 226.5, 260.75, 263.25],
            "Z_TVDSS": [-310.75, -318.125, -320.5, -332.25],
        }
    )
    if obj_type == "polygons":
        frame["POLY_ID"] = [0, 0, 1, 1]
        obj = xtgeo.Polygons(
            frame.assign(label=["lake", "lake", "map", "map"]),
            attributes={"label": "str"},
        )
        read = xtgeo.polygons_from_file
    else:
        obj = xtgeo.Points(
            frame.assign(label=["lake", "map", "a,b", 'x"y']),
            attributes={"label": "str"},
        )
        read = xtgeo.points_from_file
    data = obj.get_dataframe()
    path = tmp_path / f"{obj_type}.{fformat}"
    stream = stream_type()
    expected_rows = obj.to_file(path, fformat=fformat, attributes=["label"])

    assert obj.to_file(stream, fformat=fformat, attributes=["label"]) == expected_rows
    assert not stream.closed
    stream.seek(0)

    expected = read(path, fformat=fformat)
    actual = read(stream, fformat=fformat)
    pd.testing.assert_frame_equal(actual.get_dataframe(), expected.get_dataframe())
    pd.testing.assert_frame_equal(obj.get_dataframe(), data)


@pytest.mark.parametrize("stream_type", [io.StringIO, io.BytesIO])
def test_csv_stream_export_preserves_unicode(stream_type):
    """Check that Unicode attributes survive a CSV stream round-trip."""
    points = xtgeo.Points(
        [(11.5, 12.75, -25.0, "låke"), (21.25, 22.5, -45.0, "地図")],
        attributes={"label": "str"},
    )
    stream = stream_type()

    assert points.to_file(stream, fformat="csv", attributes=["label"]) == 2
    stream.seek(0)
    data = xtgeo.points_from_file(stream, fformat="csv").get_dataframe()
    assert data["label"].tolist() == ["låke", "地図"]


@pytest.mark.parametrize("fformat", ["xyz", "csv"])
def test_point_stream_export_respects_position_and_filter(fformat):
    """Write only matching points without overwriting the stream prefix."""
    points = xtgeo.Points(
        [(11.5, 12.75, -25.0, "keep"), (21.25, 22.5, -45.0, "discard")],
        attributes={"label": "str"},
    )
    previous = b"previous record\n"
    stream = io.BytesIO(previous)
    stream.seek(len(previous))

    assert (
        points.to_file(
            stream, fformat=fformat, attributes=["label"], pfilter={"label": ["keep"]}
        )
        == 1
    )
    assert stream.getvalue().startswith(previous)
    stream.seek(len(previous))
    data = xtgeo.points_from_file(stream, fformat=fformat).get_dataframe()
    assert data.iloc[:, :3].to_numpy().tolist() == [[11.5, 12.75, -25.0]]
