# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""GPU choice: --gpu values, GPU IDs, a child's visible GPUs, and the layout `freedirector up` plans on a machine's
GPUs (no GPU needed).

    python -m unittest tests.runtime.test_gpu_select
"""
import unittest
from unittest import mock

from freedirector.runtime import gpu_select, up

ROCM_UUID = "30313233-3435-3637-3839-616263646566"     # torch's uuid for rocm-smi's 0x0123456789abcdef


def machine(count, gib, rocm=False):
    return [{"index": i, "name": "GPU", "memory_gib": gib, "id": (f"0x{i:016x}" if rocm else f"GPU-{i:08d}-aaaa"),
             "pci": f"0000:{0x83 + 0x20 * i:02x}:00.0"} for i in range(count)]


class Spec(unittest.TestCase):
    def test_indices_and_ids(self):
        self.assertIsNone(gpu_select.parse_gpu_spec(None))
        self.assertIsNone(gpu_select.parse_gpu_spec(" "))
        self.assertEqual(gpu_select.parse_gpu_spec("0, 2"), ["0", "2"])
        self.assertEqual(gpu_select.parse_gpu_spec("GPU-abc,GPU-def"), ["GPU-abc", "GPU-def"])

    def test_bad_values(self):
        for value in ("0,", "0,GPU-abc", "1,1", "0x3e7d,0X3E7D"):
            with self.assertRaises(ValueError, msg=value):
                gpu_select.parse_gpu_spec(value)

    def test_ids(self):
        self.assertEqual(gpu_select.gpu_id(ROCM_UUID, rocm=True), "0x0123456789abcdef")
        self.assertEqual(gpu_select.gpu_id("not-hex", rocm=True), "not-hex")
        self.assertEqual(gpu_select.gpu_id("1234-5678", rocm=False), "GPU-1234-5678")
        self.assertEqual(gpu_select.gpu_id("GPU-1234", rocm=False), "GPU-1234")

    def test_resolve(self):
        gpus = machine(4, 64, rocm=True)
        self.assertEqual(gpu_select.resolve(None, gpus), [0, 1, 2, 3])
        self.assertEqual(gpu_select.resolve(["3", "1"], gpus), [3, 1])
        self.assertEqual(gpu_select.resolve(["0x0000000000000002"], gpus), [2])
        self.assertEqual(gpu_select.resolve(["0x00000000000000"], gpus[1:2]), [1])     # a prefix of 8+ characters
        with self.assertRaises(ValueError):
            gpu_select.resolve(["4"], gpus)
        with self.assertRaises(ValueError):
            gpu_select.resolve(["0x00000000"], gpus)                                    # matches all four
        with self.assertRaisesRegex(ValueError, "listed twice"):
            gpu_select.resolve(["0", "00"], gpus)
        cuda_gpus = machine(4, 64, rocm=False)
        with self.assertRaisesRegex(ValueError, "listed twice"):
            gpu_select.resolve(["GPU-00000001", "GPU-00000001-aaaa"], cuda_gpus)
        with self.assertRaisesRegex(ValueError, "listed twice"):
            gpu_select.resolve(["0x00000000000000", "0x0000000000000001"], gpus[1:2])


class ChildEnv(unittest.TestCase):
    def test_rocm_maps_through_the_parents_list(self):
        gpus = machine(4, 64, rocm=True)
        self.assertEqual(gpu_select.child_env([2, 3], gpus, True, {})["HIP_VISIBLE_DEVICES"], "2,3")
        env = gpu_select.child_env([2, 3], gpus, True, {"CUDA_VISIBLE_DEVICES": "4,5,6,7", "PATH": "/bin"})
        self.assertEqual((env["HIP_VISIBLE_DEVICES"], env["PATH"]), ("6,7", "/bin"))
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        env = gpu_select.child_env([1], gpus[:2], True, {"HIP_VISIBLE_DEVICES": "3,1"})
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "1")

    def test_cuda_by_uuid_else_by_index(self):
        env = gpu_select.child_env([1, 0], machine(2, 80), False, {})
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-00000001-aaaa,GPU-00000000-aaaa")
        gpus = [dict(g, id="") for g in machine(2, 80)]
        env = gpu_select.child_env([1], gpus, False, {"CUDA_VISIBLE_DEVICES": "5,6"})
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "6")


class Plan(unittest.TestCase):
    def test_probe_resolves_before_touching_cuda(self):
        cards = machine(3, 95)
        probe = mock.Mock(return_value=(93 * 2**30, 95 * 2**30))
        with mock.patch.dict("sys.modules", torch=mock.Mock(cuda=mock.Mock(mem_get_info=probe))):
            for spec in (None, "1,2"):
                gpu_select.probe_free(cards, False, spec)
            gpu_select.probe_free(cards, True, "1")
            with self.assertRaises(ValueError):
                gpu_select.probe_free(cards, False, "9")
            probe.assert_not_called()
            for spec in ("1", cards[1]["id"]):
                gpu_select.probe_free(cards, False, spec)
                probe.assert_called_once_with(1)
                probe.reset_mock()
            self.assertEqual([g.get("free_gib") for g in cards], [None, 93, None])
            env = gpu_select.child_env([1], cards, False, {})
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], cards[1]["id"])

    def layout(self, gpus, **kw):
        p = up.plan(gpus, **kw)
        return [(s["role"], s["name"], s["gpus"]) for s in p["servers"]], p["harness"], p["need_gib"]

    def test_mi210_node(self):
        servers, harness, need = self.layout(machine(4, 63.98, rocm=True))
        self.assertEqual(servers, [("encoder", "E", [2, 3]), ("worker", "A", [0, 1])])
        self.assertEqual(harness, 2)
        self.assertEqual(need, {0: 44, 1: 54, 2: 40.5, 3: 32.5})

    def test_h100_node(self):
        servers, harness, _ = self.layout(machine(8, 79.6))
        self.assertEqual(servers, [("encoder", "E", [7]), ("worker", "A", [0, 1]), ("worker", "B", [2, 3]),
                                   ("worker", "C", [4, 5])])
        self.assertEqual(harness, 6)

    def test_one_big_gpu_holds_all(self):
        servers, harness, need = self.layout(machine(1, 191.5, rocm=True))
        self.assertEqual(servers, [("encoder", "E", [0]), ("worker", "A", [0])])
        self.assertEqual((harness, need), (0, {0: 170}))

    def test_two_big_gpus_hold_the_encoder_and_a_worker(self):
        servers, harness, need = self.layout(machine(2, 95.0), encoder_gpus=2)
        self.assertEqual(servers, [("encoder", "E", [0, 1]), ("worker", "A", [0, 1])])
        self.assertEqual((harness, need), (0, {0: 84.5, 1: 86.5}))

    def test_without_the_encoder(self):
        servers, harness, _ = self.layout(machine(2, 79.6), encoder_gpus=0)
        self.assertEqual(servers, [("worker", "A", [0, 1])])
        self.assertEqual(harness, 0)

    @mock.patch.object(up, "_available_ram", return_value=180)
    def test_single_stream_budget(self, ram):
        card = dict(machine(1, 95)[0], free_gib=92)
        layout = up.plan([card])
        a, e = layout["servers"]
        self.assertEqual((a["name"], a["args"], a["resident_mib"]), ("A", ["--stream"], 40960))
        self.assertEqual(e["args"], ["--max-memory-gib", "16", "--answer-cache-gib", "0"])
        self.assertEqual(layout["need_gib"], {0: 92})
        self.assertEqual(self.layout([dict(card, free_gib=70)], encoder_gpus=0),
                         ([("worker", "A", [0])], 0, {0: 70}))
        for kw in (dict(workers=2), dict(worker_gpus=2), dict(encoder_gpus=2)):
            with self.assertRaises(up.UpError):
                up.plan([card], **kw)
        for g in (machine(1, 95)[0], dict(card, free_gib=91.99), dict(card, memory_gib=93)):
            with self.assertRaises(up.UpError):
                up.plan([g])
        ram.return_value = 156
        with self.assertRaisesRegex(up.UpError, "host RAM"):
            up.plan([card])
        ram.return_value = 158
        with mock.patch.object(up.ENV.TRACKER_CACHE_MIB, "value", 1024):
            with self.assertRaisesRegex(up.UpError, "host RAM"):
                up.plan([card])
        for setting in (up.ENV.STAGE, up.ENV.REVIEW_PREFETCH, up.ENV.FIT_CUDA):
            with mock.patch.object(setting, "value", 1), self.assertRaises(up.UpError):
                up.plan([card])
        for setting in (up.ENV.STREAM, up.ENV.STREAM_RESIDENT_MIB):
            with (mock.patch.object(setting, "source", setting.name),
                  mock.patch.object(setting, "value", 0), self.assertRaises(up.UpError)):
                up.plan([card])

    def test_stream_startup_rechecks_and_rolls_back(self):
        card = dict(machine(1, 95)[0], free_gib=94)
        first = ([card], [card], False)
        entry = dict(role="worker", name="A", pid=123, log="worker_A.log")
        for free, ram, ok in ((29, 120, False), (31, 103, False), (30, 104, True)):
            second = ([dict(card, free_gib=free)], [card], False)
            with (self.subTest(free=free, ram=ram),
                  mock.patch.object(up.servers, "servers", return_value=[]),
                  mock.patch.object(up.servers, "read_json", return_value=None),
                  mock.patch.object(up.servers, "write_json"),
                  mock.patch.object(up, "_gpus", side_effect=[first, first, second]),
                  mock.patch.object(up, "_available_ram", side_effect=[180, 180, ram]),
                  mock.patch.object(up, "_spawn", return_value=(mock.Mock(pid=123, **{"poll.return_value": None}),
                                                               entry)) as spawn,
                  mock.patch.object(up, "_wait_ready") as wait,
                  mock.patch.object(up, "_stop_entries") as stop):
                self.assertEqual(up.up(dry_run=True)["servers"][0]["resident_mib"], 40960)
                spawn.assert_not_called()
                if ok:
                    self.assertTrue(up.up()["ready"])
                    self.assertEqual(spawn.call_count, 2)
                    self.assertEqual(wait.call_count, 2)
                    stop.assert_not_called()
                else:
                    with self.assertRaisesRegex(up.UpError, "headroom"):
                        up.up()
                    stop.assert_called_once_with([entry], 30)
                    spawn.assert_called_once()

    def test_what_does_not_fit(self):
        for gpus, kw in ((machine(2, 79.6), {}), (machine(2, 79.6), {"encoder_gpus": 2}),
                         (machine(2, 95.0), {}), (machine(3, 63.98), {}), (machine(4, 63.98), {"workers": 2}),
                         (machine(4, 63.98), {"worker_gpus": 1}), (machine(4, 40), {}), ([], {}),
                         (machine(4, 63.98), {"encoder_gpus": 1})):
            with self.assertRaises(up.UpError, msg=f"{len(gpus)} GPUs {kw}"):
                up.plan(gpus, **kw)


if __name__ == "__main__":
    unittest.main()
