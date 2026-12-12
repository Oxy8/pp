"""Focused regression checks for the hybrid solver and benchmark placements."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from .diagnostics import CASES, ROOT, rank_masks, verify_placement
from sequential.scripts.harness import MAX_COST, Instance, exhaustive_reference, generate_instance


class HybridTests(unittest.TestCase):
    def test_hype_masks(self):
        # The two sockets reuse physical core IDs. Linux numbers SMT siblings 20 apart.
        topology = {"host": "hype", "cores": [
            [i // 10, i % 10, [i, i + 20]] for i in range(20)]}
        for name, case in CASES.items():
            if not name.startswith("hyb-"):
                continue
            rows = []
            for host in range(case.nodes):
                for local, mask in enumerate(rank_masks(case, topology)):
                    cores = sorted({(cpu % 20 // 10, cpu % 10) for cpu in mask})
                    rows.append(dict(host=host, rank=host * case.per_node + local,
                                     cpus=mask, cores=cores))
            with self.subTest(name=name):
                verify_placement(rows, case)

    def test_multirank_reduction(self):
        instances = [
            Instance(((1, 0), (1, 0), (4, 4), (0, 4), (1, 1), (2, 5), (1, 4), (3, 4)),
                     ((3, 4), (3, 5)), tuple(range(8))),
            Instance(((0, 0), (MAX_COST // 2, 0), (MAX_COST, 0), (MAX_COST, 0)),
                     (), tuple(range(4))),
            Instance(((1, 2), (3, 4)), (), (0, 1)),
            generate_instance(13, "tight", 42),
            generate_instance(15, "loose", 9),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.txt"
            for i, instance in enumerate(instances):
                instance.write(path)
                expected = exhaustive_reference(instance).text()
                for schedule in ("static", "dynamic,1"):
                    with self.subTest(instance=i, schedule=schedule):
                        run = subprocess.run(["mpiexec", "-n", "3", str(ROOT / "mpi_hybrid/build/sop_mpi"),
                                              str(path)], capture_output=True, text=True, timeout=45, check=True,
                                             env={**os.environ, "OMP_NUM_THREADS": "2", "OMP_DYNAMIC": "FALSE",
                                                  "OMP_SCHEDULE": schedule})
                        self.assertEqual(expected, run.stdout)


if __name__ == "__main__":
    unittest.main()
