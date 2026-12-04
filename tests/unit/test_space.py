import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock
from datetime import datetime

import numpy
from csep.core.catalogs import CSEPCatalog
from csep.core.forecasts import GriddedForecast, CatalogForecast
from csep.core.regions import CartesianGrid2D

from floatcsep.space import TestingSpace, conform
from floatcsep.utils.helpers import read_region_cfg

W = "2020-01-01_2021-01-01"


def grid(n=2):
    origins = numpy.array([[0.0, float(i)] for i in range(n)])
    return CartesianGrid2D.from_origins(origins, dh=1.0)


def gridded(mags, n=2, region=None):
    data = numpy.tile(numpy.arange(1, len(mags) + 1, dtype=float), (n, 1))
    return GriddedForecast(
        name="m",
        data=data,
        region=region or grid(n),
        magnitudes=numpy.array(mags),
        start_time=datetime(2020, 1, 1),
        end_time=datetime(2021, 1, 1),
    )


def space(last_bin="closed", region=None):
    return TestingSpace(
        region=region or grid(), magnitudes=numpy.array([5.0, 5.1, 5.2]), dm=0.1,
        last_bin=last_bin,
    )


class TestTestingSpace(unittest.TestCase):

    def test_from_config(self):
        cfg = read_region_cfg({"mag_min": 4.0, "mag_max": 5.0, "mag_bin": 0.5, "depth_max": 30})
        s = TestingSpace.from_config(cfg)
        numpy.testing.assert_allclose(s.magnitudes, [4.0, 4.5, 5.0])
        self.assertEqual((s.mag_min, s.mag_max, s.depth_max), (4.0, 5.5, 30))

    def test_explicit_magnitudes(self):
        cfg = read_region_cfg({"magnitudes": [6.0, 7.0, 8.0]})
        s = TestingSpace.from_config(cfg)
        self.assertEqual((cfg["mag_min"], cfg["mag_max"], s.mag_max), (6.0, 8.0, 9.0))

    def test_open_last_bin(self):
        cfg = read_region_cfg({"mag_min": 4.0, "mag_max": 5.0, "mag_bin": 0.5, "last_bin": "open"})
        s = TestingSpace.from_config(cfg)
        self.assertIsNone(s.mag_max)
        self.assertNotIn("magnitude <", " ".join(s.filters()))

    def test_bad_last_bin(self):
        cfg = read_region_cfg({"mag_min": 4.0, "mag_max": 5.0, "mag_bin": 0.5, "last_bin": "x"})
        with self.assertRaises(ValueError):
            TestingSpace.from_config(cfg)

    def test_filters(self):
        f = space().filters(datetime(2020, 1, 1), datetime(2021, 1, 1))
        self.assertEqual(f[2:], ["magnitude >= 5.0", "magnitude < 5.3"])
        self.assertTrue(f[0].startswith("origin_time >= "))
        self.assertTrue(f[1].startswith("origin_time < "))


class TestConform(unittest.TestCase):

    def test_same_bins_untouched(self):
        fc = gridded([5.0, 5.1, 5.2])
        self.assertIs(conform(fc, space(), W), fc)

    def test_bins_below_and_above_closed(self):
        fc = gridded([4.9, 5.0, 5.1, 5.2, 5.3])
        out = conform(fc, space(), W)
        numpy.testing.assert_allclose(out.magnitudes, [5.0, 5.1, 5.2])
        numpy.testing.assert_allclose(out.data[0], [2, 3, 4])
        numpy.testing.assert_allclose(fc.magnitudes, [4.9, 5.0, 5.1, 5.2, 5.3])

    def test_bins_above_open_kept(self):
        fc = gridded([5.0, 5.1, 5.2, 5.3, 5.4])
        self.assertIs(conform(fc, space("open"), W), fc)

    def test_coarser_bins_kept(self):
        fc = gridded([5.0])
        self.assertIs(conform(fc, space(), W), fc)
        fc = gridded([5.0, 5.2])
        self.assertIs(conform(fc, space(), W), fc)

    def test_misaligned_bins_raise(self):
        with self.assertRaisesRegex(ValueError, "starts at the testing minimum"):
            conform(gridded([4.95, 5.05, 5.15]), space(), W)
        with self.assertRaisesRegex(ValueError, "not testing bin edges"):
            conform(gridded([5.0, 5.15, 5.2]), space(), W)

    def test_region_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "cells"):
            conform(gridded([5.0, 5.1, 5.2], n=3), space(), W)

    def test_catalog_forecast_filters(self):
        fc = CatalogForecast.__new__(CatalogForecast)
        fc.filters, fc.apply_filters, fc.filter_spatial, fc.region = [], False, False, None
        s = space()
        out = conform(fc, s, W)
        self.assertIsNot(out, fc)
        self.assertEqual((fc.filters, fc.apply_filters), ([], False))
        self.assertTrue(out.apply_filters and out.filter_spatial)
        self.assertIs(out.region, s.region)
        self.assertEqual(out.filters, s.filters(datetime(2020, 1, 1), datetime(2021, 1, 1)))

class TestPerCell(unittest.TestCase):

    def space(self, tmp, mc=None, mask=None):
        cfg = {"region": grid(), "magnitudes": [5.0, 5.1, 5.2], "mag_bin": 0.1}
        if mc:
            Path(tmp, "mc.txt").write_text(mc)
            cfg["mc_map"] = str(Path(tmp, "mc.txt"))
        if mask:
            Path(tmp, "mask.txt").write_text(mask)
            cfg["mask"] = str(Path(tmp, "mask.txt"))
        return TestingSpace.from_config(cfg)

    def test_gridded(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = self.space(tmp, mc="0 1 5.1\n", mask="0 0\n")
        out = conform(gridded([5.0, 5.1, 5.2]), s, W)
        numpy.testing.assert_allclose(out.data, [[0, 0, 0], [0, 2, 3]])

    def test_catalog(self):
        data = numpy.array(
            [(b"1", 0, 0.5, 0.5, 1, 5.0), (b"2", 0, 1.5, 0.5, 1, 5.05), (b"3", 0, 1.5, 0.5, 1, 5.15)],
            dtype=[("id", "S256"), ("origin_time", "<i8"), ("latitude", "<f4"),
                   ("longitude", "<f4"), ("depth", "<f4"), ("magnitude", "<f4")],
        )
        with tempfile.TemporaryDirectory() as tmp:
            s = self.space(tmp, mc="0 1 5.1\n")
        out = s.filter_cells(CSEPCatalog(data=data))
        self.assertEqual([int(i) for i in out.get_event_ids()], [1, 3])


if __name__ == "__main__":
    unittest.main()
