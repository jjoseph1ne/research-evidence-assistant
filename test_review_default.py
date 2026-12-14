import unittest
from types import SimpleNamespace
from eval.workflow import review_output_mode

class DefaultReviewTests(unittest.TestCase):
 def test_virginia_qwen_new_recording_defaults_to_schema(self):
  t=SimpleNamespace(config={'model':'qwen4-max','endpoint':'https://workspace.us-east-1.maas.aliyuncs.com/v1'},record_workflow=True)
  self.assertEqual(review_output_mode(t),'json_schema')
 def test_existing_replay_stays_legacy_and_explicit_opt_in_works(self):
  t=SimpleNamespace(config={'model':'qwen4-max','endpoint':'https://workspace.us-east-1.maas.aliyuncs.com/v1'},record_workflow=False)
  self.assertEqual(review_output_mode(t),'json_object');t.config['review_output']='json_schema';self.assertEqual(review_output_mode(t),'json_schema')
 def test_other_providers_keep_existing_mode(self):
  t=SimpleNamespace(config={'model':'qwen4-max','endpoint':'https://example.org/v1'},record_workflow=True)
  self.assertEqual(review_output_mode(t),'json_object')
