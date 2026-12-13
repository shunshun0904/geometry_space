import numpy as np
import pytest

from gs import mesh


def test_tokyo_station():
    # 東京駅の3次メッシュは 53394611。駅舎は3次メッシュの北西の4分の1にある。
    code = int(mesh.latlon_to_mesh9(35.681236, 139.767125))
    assert code // 10 == 53394611
    assert code == 533946113


def test_round_trip_center():
    rng = np.random.default_rng(0)
    lat = rng.uniform(24.0, 45.5, 2000)
    lon = rng.uniform(123.0, 146.0, 2000)
    codes = mesh.latlon_to_mesh9(lat, lon)
    clat, clon = mesh.mesh9_center(codes)
    assert np.array_equal(mesh.latlon_to_mesh9(clat, clon), codes)
    # 中心は元の点から半メッシュ以内
    assert np.all(np.abs(clat - lat) <= 7.5 / 3600 + 1e-9)
    assert np.all(np.abs(clon - lon) <= 11.25 / 3600 + 1e-9)


def test_sw_corner_belongs_to_mesh():
    codes = np.array([533946113, 523505771, 644142884])
    lat, lon = mesh.mesh9_to_sw(codes)
    assert np.array_equal(mesh.latlon_to_mesh9(lat, lon), codes)


def test_shift_crosses_first_mesh_boundary():
    # 1次メッシュ 5339 の北端（2次の行7、3次の行9、北側の半分）から北へ1つ
    code = int("5339" + "7" + "6" + "9" + "1" + "3")  # 北西
    north = int(mesh.mesh9_shift(code, 1, 0))
    assert str(north) == "5439" + "0" + "6" + "0" + "1" + "1"
    # 東端（2次の列7、3次の列9、東側の半分）から東へ1つ
    code = int("5339" + "4" + "7" + "1" + "9" + "2")  # 南東
    east = int(mesh.mesh9_shift(code, 0, 1))
    assert str(east) == "5340" + "4" + "0" + "1" + "0" + "1"


def test_neighbors_and_offsets():
    code = 533946113
    nb = mesh.mesh9_neighbors(code)
    assert len({int(v) for v in nb.values()}) == 9
    assert int(nb[(0, 0)]) == code
    for (dy, dx), c in nb.items():
        oy, ox = mesh.mesh9_offset(code, c)
        assert (int(oy), int(ox)) == (dy, dx)


def test_mesh100_to_mesh9():
    # 100mメッシュの末尾2桁は（南からの行, 西からの列）
    assert int(mesh.mesh100_to_mesh9(5339461100)) == 533946111  # 南西
    assert int(mesh.mesh100_to_mesh9(5339461109)) == 533946112  # 南東
    assert int(mesh.mesh100_to_mesh9(5339461190)) == 533946113  # 北西
    assert int(mesh.mesh100_to_mesh9(5339461155)) == 533946114  # 北東


def test_mesh250_to_mesh9():
    assert int(mesh.mesh250_to_mesh9(5339461134)) == 533946113


def test_invalid_code():
    with pytest.raises(ValueError):
        mesh.mesh9_to_sw(533946115)


def test_haversine():
    # 緯度1度はおよそ 111km
    d = float(mesh.haversine_m(35.0, 139.0, 36.0, 139.0))
    assert 110_000 < d < 112_000
