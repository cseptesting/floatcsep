import unittest

from floatcsep.schema import ConfigError, check_experiment, check_entries, MODEL, TEST


class TestSchema(unittest.TestCase):

    def test_valid(self):
        check_experiment(
            {
                "name": "x",
                "time_config": {"start_date": "2020-01-01", "horizon": "1days"},
                "region_config": {"mag_min": 4.0, "last_bin": "open"},
                "input_config": {"catalog": {"mag_min": 2.5}},
            }
        )
        check_entries([{"m": {"path": "m.csv", "resources": {"cpus": 2}}}], MODEL, "model")
        check_entries({"N": {"func": "f", "type": "consistency"}}, TEST, "test")

    def test_unknown_keys(self):
        with self.assertRaisesRegex(ConfigError, "'run_mod' \\(did you mean 'run_mode'\\?\\)"):
            check_experiment({"run_mod": "parallel"})
        with self.assertRaisesRegex(ConfigError, "region_config.*'mag_mni'"):
            check_experiment({"region_config": {"mag_mni": 4}})
        with self.assertRaisesRegex(ConfigError, "input_config.catalog"):
            check_experiment({"input_config": {"catalog": {"magnitude": 4}}})
        with self.assertRaisesRegex(ConfigError, "model 'm'.*'fun'"):
            check_entries([{"m": {"fun": "run"}}], MODEL, "model")
        with self.assertRaisesRegex(ConfigError, "test 'N'"):
            check_entries([{"N": {"func": "f", "kind": "x"}}], TEST, "test")

    def test_schema_version(self):
        with self.assertRaisesRegex(ConfigError, "schema 2"):
            check_experiment({"schema": 2})

    def test_bad_entries(self):
        with self.assertRaises(ConfigError):
            check_entries([{"a": {}, "b": {}}], MODEL, "model")
        with self.assertRaises(ConfigError):
            check_entries("m", MODEL, "model")


if __name__ == "__main__":
    unittest.main()
