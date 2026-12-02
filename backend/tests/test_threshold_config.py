import json
import tempfile
import unittest
from pathlib import Path

from analysis.app import PERSISTENT_RULES
from analysis.threshold_config import THRESHOLDS_PATH, load_thresholds


class ThresholdConfigTests(unittest.TestCase):
    def _load_custom_config(self, mutate):
        data = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
        mutate(data)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "thresholds.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return load_thresholds(path)

    def test_manual_values_are_loaded_from_json(self):
        thresholds = self._load_custom_config(
            lambda data: (
                data["gaze"].update(head_turn_degrees=17),
                data["rules"]["gaze_up"].update(duration_ms=1700),
            )
        )

        self.assertEqual(thresholds.gaze.head_turn_degrees, 17)
        self.assertEqual(thresholds.rules["gaze_up"].duration_ms, 1700)

    def test_invalid_threshold_value_fails_with_configuration_error(self):
        with self.assertRaisesRegex(ValueError, "Invalid threshold configuration"):
            self._load_custom_config(
                lambda data: data["eye_quality"].update(glare_ratio_threshold=1.5)
            )

    def test_missing_rule_timing_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "do not match PERSISTENT_RULES"):
            self._load_custom_config(lambda data: data["rules"].pop("gaze_up"))

    def test_persistent_rules_use_configured_timings(self):
        configured_rules = load_thresholds().rules
        runtime_rules = {rule["type"]: rule for rule in PERSISTENT_RULES}

        self.assertEqual(set(runtime_rules), set(configured_rules))
        for rule_type, timing in configured_rules.items():
            with self.subTest(rule=rule_type):
                self.assertEqual(runtime_rules[rule_type]["duration_ms"], timing.duration_ms)
                self.assertEqual(runtime_rules[rule_type]["gap_ms"], timing.gap_ms)
                self.assertEqual(runtime_rules[rule_type]["cooldown_ms"], timing.cooldown_ms)


if __name__ == "__main__":
    unittest.main()
