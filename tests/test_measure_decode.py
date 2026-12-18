import io
import unittest
import urllib.error

from scripts import measure_decode


class MeasurementTests(unittest.TestCase):
    def simulate(self, profile, incomplete=False, pilot=False):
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

        return measure_decode.run(profile, post, pilot=pilot), requests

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

    def test_pilot_excludes_setup(self):
        result, requests = self.simulate("ds4", pilot=True)
        self.assertEqual(requests, [(2, 24), (1, 128)])
        self.assertEqual(result["decode_tok_s"], 127)

    def test_ladder_keeps_priority_record_in_shared_prefix(self):
        def tokenize(text):
            return list(text.encode())

        calls = list(measure_decode.context_requests(262144, tokenize))
        lengths = [8192, 32768, 65536, 131072, 196608, 261120]
        self.assertEqual([len(c[1]) for c in calls[1:7]], lengths)
        for _, ids, count, cache in calls[1:7]:
            self.assertTrue(cache)
            self.assertEqual(count, 128)
            self.assertEqual(ids[:7000], calls[1][1][:7000])
            self.assertIn(b"7439", bytes(ids[:7000]))
        self.assertEqual(len(calls[-2][1]), 262152)
        self.assertEqual(calls[-1][1], calls[0][1])

    def test_oversize_response_and_recovery(self):
        def post(path, **body):
            if path == "/tokenize":
                return {"tokens": list(body["content"].encode())}
            if len(body["prompt"]) > 4096:
                raise urllib.error.HTTPError("", 400, "", {}, io.BytesIO(b"context exceeded"))
            return {"content": "7439", "tokens": [42] * body["n_predict"], "timings": {}}

        rows = list(measure_decode.context_results(4096, post))
        self.assertEqual(rows[1]["inputs"], 3584)
        self.assertTrue(rows[2]["contains_code"])
        self.assertEqual((rows[3]["inputs"], rows[3]["http"]), (4104, 400))
        self.assertEqual([row["outputs"] for row in rows[4:]], [256, 1536])


if __name__ == "__main__":
    unittest.main()
