"""Validate the projection, diagnostic audio and recovery experiments."""
import base64

from . import CaptureCase
import verify_dynamic_delivery as delivery
import verify_voiceflow_holdout as holdout
import voiceflow_diagnostics as diagnostics

DEVICE = "Apple M5 Pro"


def verify_transitions(record):
    # The fixed export contains the DF projection and its shape/activation
    # closure. The C++ test repeats every ordered pair with a fresh epoch.
    require = delivery.require
    region = record["region"]
    require(len(region) == 10 and len(set(region)) == 10 and
            region[0] == 73 and region[-1] == 82 and
            all(delivery.count(i) for i in region), "DF region")
    pairs = record["pairs"]
    require(len(pairs) == 16 and {(r["from"], r["to"]) for r in pairs} ==
            {(a, b) for a in range(4) for b in range(4)}, "incomplete transition matrix")
    for r in pairs:
        require(r["frames"] == 2 * 44 and delivery.count(r["explicit_bytes"]), "work or copy count")
        for field in ("first", "next11", "other"):
            require(delivery.finite(r[field]) and r[field] <= 5e-5, "transition PCM error")
    require(record["recovered_devices"] == 3, "device recovery")
    require(delivery.count(record["scheduler_bytes"]) and record["scheduler_bytes"] > 0,
            "scheduler memory")


class DeviceAndDelivery(CaptureCase):
    def test_every_ordered_transition_and_requalification(self):
        verify_transitions(self.capture("transitions"))

    def test_diagnostic_replay(self):
        report = self.capture("diagnostics")
        self.assertEqual(report["device"], DEVICE)
        # render() verifies all six PCM tracks against every frame verdict.
        self.compare_page("diagnostics.html", diagnostics.render(report))
        for row in report["rows"]:
            self.assertTrue(delivery.count(row["copy_bytes"]))
            if row["degraded"]:
                self.assertEqual(row["executed"], 0)
            else:
                self.assertEqual(row["executed"], row["requested"])

    def test_held_out_workloads(self):
        data = self.capture("holdout")
        self.assertEqual(data["device"], DEVICE)
        summary = holdout.verify(data)
        self.assertEqual(set(summary["aggregate"]), set(holdout.POLICIES))
        self.assertEqual(len(summary["runs"]), len(holdout.POLICIES) * data["rounds"])

    def test_dual_clocks_and_recovery(self):
        results = {}
        for name in delivery.SCENARIOS:
            data = self.capture(name)
            self.assertEqual((data["device"], data["backend"], data["fixed_workers"]),
                             (DEVICE, "cpu-planned+df-router", False))
            results[name] = delivery.verify(data, name)
        full = results["recovery-full"]["recovery"]
        fast = results["recovery-fast"]["recovery"]
        for k in ("stream", "requested_pause_ms", "pause_after_input_steps", "speech_guard", "tolerance"):
            self.assertEqual(full[k], fast[k])
        for result in (full, fast):
            self.assertTrue(result["pause_observed"] and result["recovered"])
            self.assertTrue(result["reference_checked"] and result["accuracy_passed"])
        self.assertGreater(fast["state_only"], 0)
        self.assertGreater(fast["window_repairs"], 0)

    def test_reject_missing_device_and_corrupt_state(self):
        data = self.capture("transitions")
        data["pairs"][0]["first"] = 1e-2
        with self.assertRaisesRegex(ValueError, "PCM error"):
            verify_transitions(data)
        data["pairs"][0] = data["pairs"][1]
        with self.assertRaisesRegex(ValueError, "matrix"):
            verify_transitions(data)

    def test_reject_misaligned_audio_and_bad_time(self):
        data = self.capture("diagnostics")
        original = data["audio"]["delivery"]
        signal = bytearray(base64.b64decode(original, validate=True))
        signal[0] ^= 1
        data["audio"]["delivery"] = base64.b64encode(signal).decode("ascii")
        with self.assertRaisesRegex(ValueError, "PCM and delivery"):
            diagnostics.verify(data)
        data["audio"]["delivery"] = original
        data["rows"][0]["consume_ms"] = 0
        with self.assertRaisesRegex(ValueError, "timeline"):
            diagnostics.verify(data)

    def test_reject_false_holdout_accounting(self):
        data = self.capture("holdout")
        data["holdouts"][0]["runs"][0]["completed_by_deadline"] += 1
        with self.assertRaisesRegex(ValueError, "delivery accounting"):
            holdout.verify(data)

    def test_reject_changed_drain_and_recovery(self):
        data = self.capture("regular")
        data["streams"][0]["frames"] += 1
        with self.assertRaises(ValueError):
            delivery.verify(data, "regular")
        data = self.capture("recovery-fast")
        data["recovery"]["state_only"] += 1
        with self.assertRaisesRegex(ValueError, "state_only"):
            delivery.verify(data, "recovery-fast")
        data = self.capture("inject-gap")
        data["recovered_tick"] = data["injected_tick"]
        with self.assertRaisesRegex(ValueError, "gap"):
            delivery.verify(data, "inject-gap")
