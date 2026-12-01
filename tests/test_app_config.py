"""Verify ok-nsh application config, registered tasks, and native template assets."""
import importlib
from pathlib import Path
import unittest

from ok.feature.FeatureSet import FeatureSet
from src.config import config

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_TEMPLATES = (
    # nshm_automation templates
    "cart_points_label",
    "cart_respawn_choice",
    "cart_respawn_prompt",
    "cart_target_first_glyph",
    "cart_target_first_glyph_snow",
    "cart_target_left",
    "cart_target_name",
    "cart_target_name_snow",
    "cart_target_right",
    "moments_all_servers",
    "moments_same_city",
    "moments_this_server",
    "party_host_stream_label",
    "town_claim_prompt",
    # world_chat templates
    "box_chat_collapse",
    "box_chat_input",
    "box_world_label",
    "box_world_tab",
    "chat_microphone",
    "chat_navigation",
    "input_hint",
    "input_placeholder",
    "main_daily",
    "main_daily_mark",
    "main_menu",
    "send_button",
    "world_selected",
)


class AppConfigTests(unittest.TestCase):
    def test_identity_and_target_config(self):
        self.assertEqual(config["gui_title"], "ok-nsh")
        self.assertEqual(config["windows"]["exe"], ["nshm.exe"])
        self.assertIn("Pynput", config["windows"]["interaction"])
        self.assertIn("BitBlt_RenderFull", config["windows"]["capture_method"])
        self.assertTrue((ROOT / config["gui_icon"]).is_file())
        self.assertTrue((ROOT / "assets" / "nshm_features" / "farm_vision.json").is_file())

    def test_all_registered_tasks_are_importable(self):
        registered = [tuple(item) for item in config["onetime_tasks"]]
        for expected in (
            ("src.automation.task_adapter", "NshmFarmTask"),
            ("src.automation.daily_task", "NshmDailyTask"),
            ("src.automation.cart_task", "NshmCartTask"),
            ("src.world_chat.world_chat_task", "WorldChatTask"),
        ):
            self.assertIn(expected, registered)
        for module_name, class_name in registered:
            module = importlib.import_module(module_name)
            self.assertTrue(hasattr(module, class_name), f"Missing {module_name}.{class_name}")

    def test_all_native_templates_load_without_prefix(self):
        template_folder = ROOT / config["template_matching"]["template_folder"]
        self.assertTrue(template_folder.is_dir())
        features = FeatureSet(False, None, 0.01, 0.01, template_folder=str(template_folder))
        features.width, features.height = 2560, 1440
        self.assertTrue(features.process_data())
        for name in EXPECTED_TEMPLATES:
            self.assertIn(name, features.feature_dict, f"Template missing: {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
