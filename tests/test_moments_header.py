"""Real feed screenshots: tab selection must not prevent recognizing moments."""
from pathlib import Path
import unittest
import cv2
from ok.feature.FeatureSet import FeatureSet
from src.automation.daily_activity_vision import DailyActivityVision
from src.automation.farm_vision import read_image
ROOT=Path(__file__).resolve().parents[1]

class MomentsHeaderTests(unittest.TestCase):
    def setUp(self):
        self.vision=DailyActivityVision(ROOT/'assets/daily_steps')
        self.native=FeatureSet(False,None,.01,.01,template_folder=str(ROOT/'assets/templates'))
    def find(self,name,frame):
        boxes=self.native.find_feature(frame,name,threshold=.86,horizontal_variance=.01,vertical_variance=.01,limit=1)
        return boxes[0] if boxes else None
    def test_guess_and_full_server_selected_at_three_sizes(self):
        for path in [ROOT/'tests/fixtures/moments_header_reference.png',ROOT/'assets/daily_steps/01_moments.png']:
            original=read_image(path)
            for scale in [1,.75,.5]:
                with self.subTest(file=path.name,scale=scale):
                    frame=cv2.resize(original,None,fx=scale,fy=scale)
                    observed=self.vision.observe(frame,native_find=self.find)
                    self.assertEqual(observed.page,'moments')
                    self.assertIs(observed.liked,False)
                    self.assertIn('moments_like',observed.targets)
    def test_one_tab_label_is_not_enough_to_authorize_like(self):
        frame=read_image(ROOT/'tests/fixtures/moments_header_reference.png')
        observed=self.vision.observe(frame,native_find=lambda name,f:self.find(name,f) if name=='moments_all_servers' else None)
        self.assertEqual(observed.page,'unknown')
        self.assertNotIn('moments_like',observed.targets)
    def test_any_one_changed_tab_keeps_two_independent_labels(self):
        original=read_image(ROOT/'tests/fixtures/moments_header_reference.png')
        for x,y,w,h in [(582,42,68,40),(736,42,68,40),(894,42,72,40)]:
            with self.subTest(changed_tab=x):
                frame=original.copy()
                frame[y:y+h,x:x+w]=0
                observed=self.vision.observe(frame,native_find=self.find)
                self.assertEqual(observed.page,'moments')
                self.assertIn('moments_like',observed.targets)
    def test_partial_social_page_must_not_fall_through_to_main(self):
        frame=read_image(ROOT/'tests/fixtures/moments_header_reference.png')
        observed=self.vision.observe(frame)
        self.assertEqual(observed.page,'unknown')
    def test_header_without_social_navigation_does_not_authorize_like(self):
        frame=read_image(ROOT/'tests/fixtures/moments_header_reference.png').copy()
        frame[205:310,120:330]=0
        observed=self.vision.observe(frame,native_find=self.find)
        self.assertNotEqual(observed.page,'moments')
        self.assertNotIn('moments_like',observed.targets)
    def test_main_remains_main(self):
        observed=self.vision.observe(read_image(ROOT/'assets/daily_steps/31_main_hud.png'),native_find=self.find)
        self.assertEqual(observed.page,'main')

if __name__=='__main__': unittest.main(verbosity=2)
