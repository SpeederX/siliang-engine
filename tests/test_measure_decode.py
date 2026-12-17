import unittest

from scripts import measure_decode


class MeasurementTests(unittest.TestCase):
    def simulate(self, profile, incomplete=False):
        requests = []
        times = iter((5000, 1000, 3000))

        def post(path, **body):
            if path == "/apply-template":
                self.assertEqual(profile, "other")
                return {"prompt": "formatted"}
            if path == "/tokenize":
                self.assertEqual(body["add_special"], body["content"] == "formatted")
                self.assertTrue(body["parse_special"])
                return {"tokens": [2] if body["content"] == measure_decode.COUNT else [1]}
            self.assertEqual(path, "/completion")
            self.assertFalse(body["cache_prompt"])
            self.assertTrue(body["ignore_eos"])
            requests.append((body["prompt"][0], body["n_predict"]))
            return {"content": "answer", "tokens": [42] * (body["n_predict"] - int(incomplete)),
                    "stop_type": "limit", "timings": {"prompt_ms": 100, "predicted_ms": next(times)}}

        return measure_decode.run(profile, post), requests

    def test_setup_excluded_and_intervals_pooled(self):
        for profile, warm in (("qwen", (1, 257)), ("ds4", (2, 24)), ("other", (1, 65))):
            with self.subTest(profile=profile):
                result, requests = self.simulate(profile)
                self.assertEqual(requests, [warm, (1, 256), (1, 256)])
                self.assertEqual(result["decode_tok_s"], 127.5)
                self.assertEqual(result["requests"][1]["tok_s"], 255)

    def test_short_output_is_reported(self):
        with self.assertRaisesRegex(ValueError, "setup"):
            self.simulate("qwen", incomplete=True)


if __name__ == "__main__":
    unittest.main()
