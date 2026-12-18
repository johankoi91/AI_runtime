"""Offline regression checks for the saved heterogeneous Hush experiments."""
import copy
import gzip
import hashlib
import json
import math
from . import CaptureCase
import verify_realtime as realtime
import verify_voiceflow_industry as industry
import voiceflow_routes_report as routes
import voiceflow_industry_report as industry_page

ORDER = ("baseline", "cpu", "metal", "tensorops", "coreml", "round_robin", "queue", "pressure", "auto")
LEVELS = (1, 2, 4, 8, 16, 32, 48, 64, 80, 96, 128, 136, 144, 152, 160)
DEVICE = "Apple M5 Pro"


def check_routes(data):
    routes.validate(data)
    check = realtime.require
    check(data["device"] == DEVICE, "unexpected route device")
    check([(r["round"], r["policy"]) for r in data["runs"]] ==
          [(1, key) for key in ORDER] + [(2, key) for key in reversed(ORDER)], "missing paired strategy")
    for profile in data["profiles"]:
        if profile["eligible"]:
            check(profile["worst_error"] <= 5e-5 and min(profile["median_us"]) > 0,
                  "unqualified profile enabled")
    for run in data["runs"]:
        n, trace, policy = run["frames"], run["trace"], run["policy"]
        check(n == 180 and sum(run["routes"]) == n and run["accuracy_pass"] is (run["max_error"] <= 5e-5),
              "invalid run totals")
        check(run["pressure_bytes"] > 0 and run["compute_fma"] > 0, "missing interference")
        if policy == "baseline":
            check(not trace and run["routes"] == [n, 0, 0, 0] and not run["degraded"], "invalid baseline")
            continue
        phase = ((0, 1, 2, 0, 2, 1), (2, 0, 1, 2, 1, 0))[run["round"] - 1]
        counts = [0] * 4
        for f in trace:
            i, actual, requested = f["frame"], f["executed"], f["requested"]
            check(f["load"] == phase[i // 30] and f["profile_load"] == (0 if policy == "queue" else f["load"]),
                  "incorrect pressure phase")
            if policy in ORDER[1:5]:
                check(requested == ORDER.index(policy) - 1, "wrong fixed path")
            if policy == "round_robin":
                # The single analysis hop before scoring advances the route cursor.
                check(requested == (trace[0]["requested"] + i) % 4, "rotation changed")
            check(f["forecast"][actual] >= 0 and (actual == 0 if f["degraded"] else actual == requested),
                  "ineligible or unexplained execution")
            # Shared projection buffers can make a successful device step
            # free of explicit copies. Keep the measured byte count.
            check(realtime.nonnegative(f["copy_bytes"]), "invalid copy count")
            counts[actual] += 1
        check(counts == run["routes"] and sum(f["degraded"] for f in trace) == run["degraded"],
              "execution totals changed")
        check(sum(f["copy_bytes"] for f in trace) == run["copy_bytes"], "copy accounting")
        check(sum(f["ready_ms"] <= 30 for f in trace) == run["enhanced"], "deadline accounting")
        realtime.same(industry.p99([f["ready_ms"] for f in trace]), run["p99_ms"], "ready P99")
        realtime.same(max(f["error"] for f in trace), run["max_error"], "waveform error")
        for key, field in (("decision_us", "decision_us"), ("elapsed_us", "projection_us")):
            realtime.same(sum(f[key] for f in trace) / n, run[field], field)


def check_quality(data):
    check = realtime.require
    check(data["device"] == DEVICE and data["ok"] is True and
          (data["rate"], data["hop"], data["tolerance"]) == (16000, 160, 5e-5), "wrong quality settings")
    cases, events = data["cases"], data["events"]
    check([(c["main"], c["background_db"]) for c in cases] ==
          [(role, level) for role in "AB" for level in (None, -24, -18, -12, -3, 0)], "quality matrix")
    check([(e["main"], e["window"]) for e in events] ==
          [(role, i) for role in "AB" for i in range(1, 9)], "missing recovery window")
    check((data["warm_frames"], data["gap_frames"], data["seam_sample"]) == (48, 8, 8800), "seam changed")
    for row in cases + events:
        check(row["samples"] > 0 and all(name in data["pcm16_clipped_samples"]
              for name in row["tracks"].values()), "unknown audio track")
    for c in cases:
        for name in ("model", "guard"):
            check(0 <= realtime.number(c[name + "_max_abs"]) <= data["tolerance"], "waveform mismatch")
            check(abs(realtime.number(c[name + "_db"]) - realtime.number(c["scalar_" + name + "_db"]))
                  < .01, "changed SI-SDR")
    for e in events:
        for name in ("full", "skip", "repair"):
            m = e[name]
            check(0 <= m["first_max_abs"] <= m["max_abs"] and 0 <= m["next_11_max_abs"] <= m["max_abs"]
                  and m["before_max_abs"] == 0, "inconsistent seam measurements")
        check(e["full"]["max_abs"] == 0 and e["repair"]["max_abs"] <= data["tolerance"], "failed repair")
    check(max(max(c["model_max_abs"], c["guard_max_abs"]) for c in cases) == data["max_scalar_error"],
          "wrong scalar error")
    check(max(e["repair"]["max_abs"] for e in events) == data["max_repair_error"] and
          max(e["skip"]["max_abs"] for e in events) == data["max_drop_error"] > data["tolerance"],
          "wrong recovery error")


def check_stage(stage):
    check = realtime.require
    for key in ("check", "check-mic", "check-elastic", "check-controls"):
        run = stage[key]
        check(run["ok"] is True and run["webkit_checked"] is True, "missing WebKit confirmation")
        check(all(realtime.nonnegative(run[k]) for k in ("frames", "enhanced", "missing")) and
              realtime.nonnegative(run.get("fallback", 0)) and run["frames"] > 0 and
              run["frames"] == run["enhanced"] + run.get("fallback", 0) + run["missing"], "lost deliveries")
        if key == "check-mic":
            check(run["fixture"] is True and run["physical_input"] is False and
                  run["decoded_tracks"] == 2, "incorrect microphone provenance")
            continue
        check(run["device"] == DEVICE and run["type"] == "done", "incomplete stage run")
        if key == "check":
            check(run["frames"] == run["total_frames"] == run["observed_frames"] and
                  run["background_completed"] == run["background_expected"], "incomplete fixed test")
            continue
        check(run["duration_s"] == 20 and run["frames"] == run["planned"] and
              (run["peak_requested"], run["peak_admitted"]) == (48, 32), "incomplete dynamic test")
        check(run["background_due"] == run["background_submitted"] == run["background_completed"]
              and 0 <= run["background_by_last_deadline"] <= run["background_completed"], "background mismatch")
        totals = run["projection_routes"]
        check(len(totals) == 4 and all(realtime.nonnegative(n) for n in totals)
              and sum(totals) >= run["observed_frames"] and 0 <= run["projection_degraded"] <= totals[0]
              and 0 <= run["projection_switches"] <= sum(totals) and run["projection_decision_us"] > 0,
              "projection accounting")
        check(run["projection_policy"] in ("auto", "round_robin") and
              math.isfinite(run["all_p99_ms"]) and run["all_p99_ms"] > 0, "invalid live measurement")
        if key == "check-controls":
            check(run["controls_checked"] is True and sum(totals[1:]) > 0, "missing forced-device control")


class RouteEvidence(CaptureCase):
    def test_route_trace_and_exact_offline_replay(self):
        data = self.read("routes.json.gz")
        check_routes(data)
        self.compare_page("routes.html", routes.render(data))

    def test_current_industry_page(self):
        page = industry_page.render(self.directory)
        self.compare_page("industry.html", page)
        for name in ("CPUExecutionProvider", "CoreMLExecutionProvider", "HushPlan"):
            self.assertIn(name, page)
        self.assertNotIn('id="machines"', page)

    def test_industry_summary_from_original_frames(self):
        raw = gzip.decompress(self.directory.joinpath("industry.json.gz").read_bytes())
        recorded = self.read("industry.json")
        self.assertEqual(recorded["trace_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(recorded["voiceflow_backend"], "PlannedCPU/HushPlan")
        self.assertEqual(recorded["device"], DEVICE)
        rebuilt = industry.verify(json.loads(raw))
        # Retained independent comparison; no cross-version timing claims.
        for kind, keys in (("graphs", ("round", "engine", "steps", "mean_us", "p99_us")),
                           ("runs", ("round", "policy", "sessions", "complete", "frames",
                                     "enhanced", "fallback", "missing", "p99_ms", "cpu_ms_per_audio_s"))):
            self.assertEqual(len(rebuilt[kind]), len(recorded[kind]))
            for actual, saved in zip(rebuilt[kind], recorded[kind]):
                for key in keys:
                    self.assertEqual(actual.get(key), saved.get(key), key)
        for engine in rebuilt["engines"]:
            for level in ("1", "8"):
                for key in ("cpu_ms_per_audio_s", "p99_ms", "enhanced_pct"):
                    self.assertEqual(rebuilt["aggregate"]["paced"][level][engine][key],
                                     recorded["aggregate"]["paced"][level][engine][key])
            self.assertEqual(rebuilt["aggregate"]["graphs"][engine]["mean_us"],
                             recorded["aggregate"]["graphs"][engine]["mean_us"])

    def test_capacity_and_complete_fault_traces(self):
        reports = self.read("capacity.json.gz")
        self.assertEqual(set(reports), {f"cap-{n}-{r}" for n in LEVELS for r in (1, 2)}
                         | set(realtime.STALL_MS) | {"sustain"})
        for name, report in reports.items():
            with self.subTest(run=name):
                self.assertEqual(report["device"], DEVICE)
                if name in realtime.STALL_MS:
                    self.assertEqual(report["scenario"], name)
                    with realtime.read(self.path(name + ".jsonl.gz")) as f:
                        self.assertTrue(realtime.verify(report, (json.loads(line) for line in f))["trace_checked"])
                else:
                    realtime.verify(report)
                    if name == "sustain":
                        self.assertEqual((report["sessions"], report["seconds"]), (32, 300))
                    else:
                        self.assertEqual(report["sessions"], int(name.split("-")[1]))
                        self.assertEqual(report["run_id"], name)

    def test_quality(self):
        check_quality(self.read("quality.json"))

    def test_final_build_and_injected_discontinuity(self):
        d = self.read("final-stage.json")
        check_stage(d)
        for name in ("check-elastic", "check-controls", "injected"):
            row = d[name]
            self.assertEqual(row["planned"], row["frames"])
            self.assertEqual(row["planned"], row["submitted"] + row["dropped_input"])
            self.assertEqual(row["submitted"], row["observed_frames"] + row["discarded"])
            self.assertEqual(row["frames"], sum(row[k] for k in ("enhanced","fallback","missing")))
            self.assertEqual(row["resets"], row["queue_full"] + row["queue_busy"] + row["injected_gaps"])
        self.assertTrue(all(d["check-controls"]["projection_routes"]))
        row = self.read("gaps/inject-gap.json.gz")
        self.assertEqual(len(row.pop("timeline")), 200)
        self.assertEqual(row, d["injected"])
        self.assertEqual(row["injected_gaps"], 1)
        self.assertGreater(row["recovered_tick"], row["injected_tick"])
        self.assertGreaterEqual(row["missing"], row["dropped_input"])

    def test_real_clock_and_queue_ablation(self):
        for report in self.read("clocks.json.gz").values():
            realtime.verify(report)
        data = self.read("ab.json.gz")
        for i in (1,2):
            fixed, adaptive = data[f"fixed-{i}"], data[f"adaptive-{i}"]
            self.assertTrue(fixed["fixed_workers"])
            self.assertFalse(adaptive["fixed_workers"])
            self.assertEqual(fixed["submitted"], adaptive["submitted"])
            for r in (fixed, adaptive):
                self.assertEqual(len(r["timeline"]), 200)
                self.assertEqual(r["frames"], r["submitted"])
                self.assertEqual(r["background_due"], 320)
                self.assertTrue(all(p["copy_probe_gb_s"]>0 for p in r["timeline"]))
            self.assertEqual([p["requested"] for p in fixed["timeline"]],
                             [p["requested"] for p in adaptive["timeline"]])

    def test_reject_changed_route_measurements(self):
        original = self.read("routes.json.gz")
        for key, value in (("frame", 8), ("load", 2), ("executed", 1), ("forecast", [1]),
                           ("copy_bytes", 999), ("elapsed_us", float("nan"))):
            with self.subTest(field=key):
                data = copy.deepcopy(original)
                data["runs"][1]["trace"][0][key] = value
                with self.assertRaises(ValueError):
                    check_routes(data)

    def test_reject_corrupt_summary_and_stream(self):
        cases = self.read("quality.json")
        cases["events"][0]["repair"]["first_max_abs"] = .5
        with self.assertRaises(ValueError):
            check_quality(cases)
        for key in ("check-elastic", "check-controls"):
            stage = self.read("final-stage.json")
            row = stage[key]
            row["projection_routes"] = [0, 0, 0, 0]
            with self.assertRaises(ValueError):
                check_stage(stage)
        original = self.read("capacity.json.gz")["steady"]
        with realtime.read(self.path("steady.jsonl.gz")) as f:
            first = json.loads(next(f))
            first["epoch"] += 1
            with self.assertRaisesRegex(ValueError, "discontinuity"):
                realtime.verify(original, [first])
        raw = self.read("industry.json.gz")
        raw["graphs"].pop()
        with self.assertRaises(ValueError):
            industry.verify(raw)
