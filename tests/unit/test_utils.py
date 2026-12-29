import os.path
import tempfile
import unittest
import numpy
from datetime import datetime

import csep
import csep.plots
import csep.core.regions

import floatcsep
import floatcsep.utils.accessors
from floatcsep.utils.helpers import (
    parse_timedelta_string,
    time_windows_ti,
    read_time_cfg,
    read_region_cfg,
    read_input_cfg,
    parse_region,
    parse_csep_func,
    time_windows_td,
)

root_dir = os.path.dirname(os.path.abspath(__file__))


class CsepFunctionTest(unittest.TestCase):

    def test_parse_csep_func(self):
        self.assertIsInstance(
            parse_csep_func("load_gridded_forecast"), csep.load_gridded_forecast.__class__
        )
        self.assertIsInstance(
            parse_csep_func("join_struct_arrays"), csep.utils.join_struct_arrays.__class__
        )
        self.assertIsInstance(
            parse_csep_func("plot_consistency_test"),
            csep.plots.plot_consistency_test.__class__,
        )
        self.assertIsInstance(
            parse_csep_func("italy_csep_region"), csep.core.regions.italy_csep_region.__class__
        )
        self.assertIsInstance(
            parse_csep_func("from_zenodo"),
            floatcsep.utils.accessors.from_zenodo.__class__,
        )
        self.assertRaises(AttributeError, parse_csep_func, "panic_button")


class TimeUtilsTest(unittest.TestCase):

    def test_parse_time_window(self):
        dt = "1Year"
        self.assertEqual(parse_timedelta_string(dt), "1-years")
        dt = "7-Days"
        self.assertEqual(parse_timedelta_string(dt), "7-days")
        dt = "1- mOnThS"
        self.assertEqual(parse_timedelta_string(dt), "1-months")
        dt = "20        days"
        self.assertEqual(parse_timedelta_string(dt), "20-days")
        dt = "1decade"
        self.assertRaises(ValueError, parse_timedelta_string, dt)

    def test_time_windows_ti(self):
        start = datetime(2014, 1, 1)
        end = datetime(2022, 1, 1)

        self.assertEqual(time_windows_ti(start_date=start, end_date=end), [(start, end)])

        t1 = [
            (datetime(2014, 1, 1), datetime(2018, 1, 1)),
            (datetime(2018, 1, 1), datetime(2022, 1, 1)),
        ]
        self.assertEqual(time_windows_ti(start_date=start, end_date=end, intervals=2), t1)
        self.assertEqual(time_windows_ti(start_date=start, end_date=end, horizon="4-years"), t1)
        self.assertEqual(time_windows_ti(start_date=start, intervals=2, horizon="4-years"), t1)

        t2 = [
            (datetime(2014, 1, 1, 0, 0), datetime(2015, 2, 22, 10, 17, 8, 571428)),
            (
                datetime(2015, 2, 22, 10, 17, 8, 571428),
                datetime(2016, 4, 14, 20, 34, 17, 142857),
            ),
            (
                datetime(2016, 4, 14, 20, 34, 17, 142857),
                datetime(2017, 6, 6, 6, 51, 25, 714285),
            ),
            (datetime(2017, 6, 6, 6, 51, 25, 714285), datetime(2018, 7, 28, 17, 8, 34, 285714)),
            (
                datetime(2018, 7, 28, 17, 8, 34, 285714),
                datetime(2019, 9, 19, 3, 25, 42, 857142),
            ),
            (
                datetime(2019, 9, 19, 3, 25, 42, 857142),
                datetime(2020, 11, 9, 13, 42, 51, 428571),
            ),
            (datetime(2020, 11, 9, 13, 42, 51, 428571), datetime(2022, 1, 1, 0, 0)),
        ]
        self.assertEqual(time_windows_ti(start_date=start, end_date=end, intervals=7), t2)

    def test_time_windows_td(self):
        start = datetime(2010, 1, 1)
        end = datetime(2020, 1, 1)

        self.assertEqual(
            time_windows_td(start_date=start, end_date=end, timeintervals=1), [(start, end)]
        )

        self.assertEqual(
            time_windows_td(start_date=start, end_date=end, timeintervals=5),
            [
                (datetime(2010, 1, 1, 0, 0), datetime(2012, 1, 1, 9, 36)),
                (datetime(2012, 1, 1, 9, 36), datetime(2013, 12, 31, 19, 12)),
                (datetime(2013, 12, 31, 19, 12), datetime(2016, 1, 1, 4, 48)),
                (datetime(2016, 1, 1, 4, 48), datetime(2017, 12, 31, 14, 24)),
                (datetime(2017, 12, 31, 14, 24), datetime(2020, 1, 1, 0, 0)),
            ],
        )

        self.assertEqual(
            time_windows_td(start_date=start, timeintervals=1, horizon="1-years"),
            [(datetime(2010, 1, 1, 0, 0), datetime(2011, 1, 1, 0, 0))],
        )
        self.assertEqual(
            time_windows_td(start_date=start, timeintervals=5, horizon="5-days"),
            [
                (datetime(2010, 1, 1, 0, 0), datetime(2010, 1, 6, 0, 0)),
                (datetime(2010, 1, 6, 0, 0), datetime(2010, 1, 11, 0, 0)),
                (datetime(2010, 1, 11, 0, 0), datetime(2010, 1, 16, 0, 0)),
                (datetime(2010, 1, 16, 0, 0), datetime(2010, 1, 21, 0, 0)),
                (datetime(2010, 1, 21, 0, 0), datetime(2010, 1, 26, 0, 0)),
            ],
        )
        self.assertEqual(
            time_windows_td(
                start_date=start, end_date=end, horizon="10-years", timeoffset="10-years"
            ),
            [(datetime(2010, 1, 1, 0, 0), datetime(2020, 1, 1, 0, 0))],
        )
        with self.assertRaises(ValueError):
            time_windows_td(
                start_date=start, end_date=end, horizon="12-years", timeoffset="10-years"
            )
        self.assertEqual(
            time_windows_td(
                start_date=start, end_date=end, horizon="5-years", timeoffset="5-years"
            ),
            [
                (datetime(2010, 1, 1, 0, 0), datetime(2015, 1, 1, 0, 0)),
                (datetime(2015, 1, 1, 0, 0), datetime(2020, 1, 1, 0, 0)),
            ],
        )
        self.assertEqual(
            time_windows_td(
                start_date=start, end_date=end, horizon="5-years", timeoffset="3-years"
            ),
            [
                (datetime(2010, 1, 1, 0, 0), datetime(2015, 1, 1, 0, 0)),
                (datetime(2013, 1, 1, 0, 0), datetime(2018, 1, 1, 0, 0)),
            ],
        )
        self.assertEqual(
            time_windows_td(
                start_date=start,
                end_date=datetime(2010, 2, 1),
                horizon="14-days",
                timeoffset="7-days",
            ),
            [
                (datetime(2010, 1, 1, 0, 0), datetime(2010, 1, 15, 0, 0)),
                (datetime(2010, 1, 8, 0, 0), datetime(2010, 1, 22, 0, 0)),
                (datetime(2010, 1, 15, 0, 0), datetime(2010, 1, 29, 0, 0)),
            ],
        )
        self.assertEqual(
            time_windows_td(
                start_date=start,
                timeintervals=3,
                horizon="3-years",
                timeoffset="1-years",
            ),
            [
                (datetime(2010, 1, 1, 0, 0), datetime(2013, 1, 1, 0, 0)),
                (datetime(2011, 1, 1, 0, 0), datetime(2014, 1, 1, 0, 0)),
                (datetime(2012, 1, 1, 0, 0), datetime(2015, 1, 1, 0, 0)),
            ],
        )

    def test_time_windows_td_offset(self):
        windows = time_windows_td(
            start_date=datetime(2020, 1, 1),
            end_date=datetime(2020, 1, 10),
            horizon="7-days",
            offset="1-days",
        )
        self.assertEqual(len(windows), 3)
        self.assertEqual(windows[-1], (datetime(2020, 1, 3), datetime(2020, 1, 10)))

    def test_time_windows_td_calendar(self):
        windows = time_windows_td(start_date=datetime(2020, 1, 15), intervals=3, horizon="1-months")
        self.assertEqual(
            [w[0] for w in windows],
            [datetime(2020, 1, 15), datetime(2020, 2, 15), datetime(2020, 3, 15)],
        )
        windows = time_windows_td(start_date=datetime(2020, 1, 1), intervals=2, horizon="1-weeks")
        self.assertEqual(windows[0], (datetime(2020, 1, 1), datetime(2020, 1, 8)))
        windows = time_windows_ti(start_date=datetime(2010, 1, 1), intervals=2, horizon="2.5-years")
        self.assertEqual(windows[1], (datetime(2012, 7, 1), datetime(2015, 1, 1)))

    def test_time_windows_td_partial(self):
        with self.assertLogs("floatLogger", level="WARNING") as logs:
            windows = time_windows_td(
                start_date=datetime(2020, 1, 1), end_date=datetime(2020, 1, 10), horizon="4-days"
            )
        self.assertEqual(len(windows), 2)
        self.assertIn("2020-01-09_2020-01-13", logs.output[0])

    def test_read_time_config_values(self):
        from datetime import date

        cfg = read_time_cfg(
            {"start_date": date(2020, 1, 1), "end_date": date(2020, 1, 4), "horizon": 1,
             "offset": "1day", "exp_class": "time-dependent"}
        )
        self.assertEqual(cfg["exp_class"], "td")
        self.assertEqual(cfg["horizon"], "1-days")
        self.assertEqual(len(cfg["time_windows"]), 3)
        cfg = read_time_cfg({"start_date": datetime(2010, 1, 1), "horizon": 1.0, "intervals": 2})
        self.assertEqual(cfg["time_windows"][1], (datetime(2011, 1, 1), datetime(2012, 1, 1)))
        with self.assertRaises(ValueError):
            read_time_cfg({"start_date": datetime(2010, 1, 1), "exp_class": "x"})

    def test_read_time_config(self):
        start = datetime(2014, 1, 1)
        end = datetime(2022, 1, 1)
        intervals = 2
        config = {"start_date": start, "end_date": end, "intervals": intervals}
        self.assertEqual(read_time_cfg(None, **config), read_time_cfg(config))

        short_config = {"start_date": start, "end_date": end}
        time_config = {"intervals": 2}
        full_config = {"start_date": start, "end_date": end, "intervals": 2}
        self.assertEqual(
            read_time_cfg(time_config, **short_config), read_time_cfg(None, **full_config)
        )


class RegionUtilsTest(unittest.TestCase):

    def test_magnitudes_depth(self):
        magnitudes = numpy.array([1, 1.1, 1.2])
        mag_min = 1
        mag_max = 1.2
        mag_bin = 0.1
        depth_max = 1.0
        depth_min = 0.0

        config = {
            "mag_min": mag_min,
            "mag_max": mag_max,
            "mag_bin": mag_bin,
            "depth_min": depth_min,
            "depth_max": depth_max,
        }

        region_config = read_region_cfg(config)
        self.assertEqual(8, len(region_config))
        numpy.testing.assert_equal(magnitudes, region_config["magnitudes"])
        numpy.testing.assert_equal(numpy.array([depth_min, depth_max]), region_config["depths"])

    def test_region(self):
        region_origins = numpy.array([[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]])
        region_path = os.path.join(
            os.path.dirname(__file__), "../artifacts", "regions", "mock_region"
        )
        config = {
            "region": region_path,
            "mag_min": 1,
            "mag_max": 1.2,
            "mag_bin": 0.1,
            "depth_min": 0,
            "depth_max": 1,
        }

        region_config = read_region_cfg(config)
        self.assertEqual(9, len(region_config))
        numpy.testing.assert_equal(region_origins, region_config["region"].origins())

        config = {
            "region": "italy_csep_region",
            "mag_min": 1,
            "mag_max": 1.2,
            "mag_bin": 0.1,
            "depth_min": 0,
            "depth_max": 1,
        }
        region_path = os.path.join(
            os.path.dirname(__file__), "../artifacts", "regions", "italy_midpoints"
        )
        midpoints = numpy.genfromtxt(region_path)
        region_config = read_region_cfg(config)
        numpy.testing.assert_almost_equal(midpoints, region_config["region"].midpoints())

    def test_parse_region(self):
        region, path = parse_region(None)
        self.assertIsNone(region)
        self.assertIsNone(path)

        region, path = parse_region("italy_csep_region")
        self.assertEqual("italy_csep_region", region.name)
        self.assertIsNone(path)
        self.assertIsNone(region.magnitudes)

        region_file = os.path.join(root_dir, "../artifacts", "regions", "mock_region")
        region, path = parse_region(region_file, magnitudes=numpy.array([1.0]))
        self.assertEqual(region_file, path)
        self.assertEqual(4, region.num_nodes)

    def test_sparse_region_keeps_gaps_outside_catalog(self):
        offsets = [0, 1, 3, 5]
        origins = [(80 + i / 4, 42 + j / 4) for i in offsets for j in offsets]
        with tempfile.TemporaryDirectory() as tmp:
            numpy.savetxt(os.path.join(tmp, "region.txt"), origins)
            region, _ = parse_region("region.txt", path=tmp)

        self.assertEqual(region.dh, 0.25)
        lon, lat = numpy.array(origins).T
        numpy.testing.assert_array_equal(
            region.get_index_of(lon + 0.125, lat + 0.125), numpy.arange(len(origins))
        )
        numpy.testing.assert_array_equal(
            region.get_masked([80.125, 80.625, 80.875], [42.125, 42.125, 42.625]),
            [False, True, True],
        )

    def test_single_row_region_with_decimal_spacing(self):
        with tempfile.TemporaryDirectory() as tmp:
            numpy.savetxt(
                os.path.join(tmp, "line.csv"),
                [(80.4, 42), (80.1, 42), (80, 42), (80.6, 42)],
                delimiter=",",
                header="lon,lat",
            )
            region, _ = parse_region("line.csv", path=tmp)
        self.assertAlmostEqual(region.dh, 0.1)
        numpy.testing.assert_array_equal(
            region.get_masked([80.05, 80.25, 80.45], [42.05] * 3), [False, True, False]
        )

    def test_region_without_inferable_spacing(self):
        with tempfile.TemporaryDirectory() as tmp:
            for origins in (
                [(0, 0)],
                [(0, 0), (0.2, 0), (0.5, 0)],
                [(0, 0), (1e-12, 0), (1, 0)],
            ):
                with self.subTest(origins=origins):
                    numpy.savetxt(os.path.join(tmp, "region.txt"), origins)
                    with self.assertRaisesRegex(ValueError, "spacing"):
                        parse_region("region.txt", path=tmp)


class InputConfigTest(unittest.TestCase):

    region_config = {
        "region": "italy_csep_region",
        "mag_min": 4.0,
        "mag_max": 8.0,
        "mag_bin": 0.1,
        "depth_min": 0,
        "depth_max": 30,
    }

    def test_empty(self):
        self.assertEqual({}, read_input_cfg(None, self.region_config))
        self.assertEqual({}, read_input_cfg({}, self.region_config))

    def test_defaults(self):
        cfg = read_input_cfg({"catalog": {}}, self.region_config)["catalog"]
        self.assertEqual(4.0, cfg["mag_min"])
        self.assertEqual(8.0, cfg["mag_max"])
        self.assertIsNone(cfg["region"])
        self.assertNotIn("depth_min", cfg)
        self.assertNotIn("start_date", cfg)

    def test_explicit(self):
        config = {
            "catalog": {
                "region": "italy_csep_collection_region",
                "mag_min": 2.5,
                "depth_max": 30,
                "start_date": "2005-01-01T00:00:00",
            }
        }
        cfg = read_input_cfg(config, self.region_config)["catalog"]
        self.assertEqual("italy_csep_collection_region", cfg["region"].name)
        self.assertEqual(2.5, cfg["mag_min"])
        self.assertEqual(8.0, cfg["mag_max"])
        self.assertEqual(30, cfg["depth_max"])
        self.assertEqual(datetime(2005, 1, 1), cfg["start_date"])
        self.assertNotIn("path", cfg)
        # the input dictionary is not modified
        self.assertEqual("italy_csep_collection_region", config["catalog"]["region"])

    def test_region_file(self):
        region_file = os.path.join(root_dir, "../artifacts", "regions", "mock_region")
        cfg = read_input_cfg({"catalog": {"region": region_file}}, self.region_config)
        self.assertEqual(region_file, cfg["catalog"]["path"])
        self.assertEqual(4, cfg["catalog"]["region"].num_nodes)

    def test_unknown_key(self):
        with self.assertRaises(ValueError):
            read_input_cfg({"catalog": {"mag_bin": 0.1}}, self.region_config)
