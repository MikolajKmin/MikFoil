from pathlib import Path

import numpy as np
import pytest

from mikfoil import MeshConfig, create_airfoil
from mikfoil.geometry.geometry_main import close_trailing_edge
from mikfoil.geometry.naca import NACA5_CONSTANTS, compute_naca5_camber

AIRFOIL_DATA = Path(__file__).parents[1] / "data" / "airfoil_data"


def test_naca_name_can_be_written_in_different_ways() -> None:
    airfoils = [create_airfoil(name) for name in ("NACA0012", "naca 0012", "NACA-0012", "0012")]
    for airfoil in airfoils[1:]:
        assert np.array_equal(airfoil.points, airfoils[0].points)


def test_naca0012_shape() -> None:
    airfoil = create_airfoil("NACA0012")
    assert np.allclose(airfoil.upper_surface[:, 1], -airfoil.lower_surface[:, 1])
    assert airfoil.upper_surface[:, 1].max() == pytest.approx(0.06, abs=1e-4)
    assert airfoil.points[0] == pytest.approx([1.0, 0.0])
    assert airfoil.points[-1] == pytest.approx([1.0, 0.0])


def test_naca4412_has_its_camber_at_40_percent() -> None:
    airfoil = create_airfoil("NACA4412", MeshConfig(fineness=4))
    x = np.linspace(0.01, 0.99, 99)
    upper = np.interp(x, *airfoil.upper_surface.T)
    lower = np.interp(x, *airfoil.lower_surface.T)
    camber = 0.5 * (upper + lower)
    assert camber.max() == pytest.approx(0.04, abs=1e-3)
    assert x[camber.argmax()] == pytest.approx(0.40, abs=0.03)


@pytest.mark.parametrize("key", NACA5_CONSTANTS)
def test_naca5_max_camber_sits_where_the_name_says(key: tuple[int, int]) -> None:
    x = np.linspace(0.0, 1.0, 20001)
    camber, slope = compute_naca5_camber(f"2{key[0]}{key[1]}12", x)
    assert x[camber.argmax()] == pytest.approx(0.05 * key[0], abs=0.002)
    assert camber[-1] == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(slope, np.gradient(camber, x), atol=2e-3)


@pytest.mark.parametrize("name", ["NACA00", "NACA99912", "NACA64A210"])
def test_unknown_naca_name_is_an_error(name: str) -> None:
    with pytest.raises(ValueError, match="Unsupported NACA"):
        create_airfoil(name)


def test_selig_and_lednicer_files_give_the_same_airfoil() -> None:
    selig = create_airfoil(AIRFOIL_DATA / "NACA_23015_Selig.txt")
    lednicer = create_airfoil(AIRFOIL_DATA / "NACA_23015_Lednicer.txt")
    x = np.linspace(0.02, 0.98, 50)
    for surface in ("upper_surface", "lower_surface"):
        y_selig = np.interp(x, *getattr(selig, surface).T)
        y_lednicer = np.interp(x, *getattr(lednicer, surface).T)
        assert np.allclose(y_selig, y_lednicer, atol=1e-3)


def test_file_that_starts_with_the_lower_surface(tmp_path: Path) -> None:
    file = tmp_path / "airfoil.dat"
    file.write_text("Name\n1.0 -0.01\n0.5 -0.05\n0.0 0.0\n0.5 0.05\n1.0 0.01\n", encoding="utf-8")
    airfoil = create_airfoil(file)
    assert airfoil.upper_surface[:, 1].mean() > airfoil.lower_surface[:, 1].mean()


def test_open_trailing_edge_is_closed() -> None:
    upper, lower = close_trailing_edge(
        np.array([[0.0, 0.0], [1.0, 0.002]]), np.array([[0.0, 0.0], [1.0, -0.002]]), chord=1.0
    )
    assert np.allclose(upper, [[0.0, 0.0], [1.0, 0.0]])
    assert np.allclose(lower, [[0.0, 0.0], [1.0, 0.0]])
