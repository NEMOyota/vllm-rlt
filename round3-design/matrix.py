"""Generate the run order and NIXL sweep cells without submitting a job."""
import csv
from pathlib import Path


def cells():
    # Balanced first-order crossover. Reuse each arm across compatible cells.
    for budget in ("fixed_kv", "equal_memory"):
        for rep, order in enumerate(("ABDC", "BCAD", "CDBA", "DACB"), 1):
            for arm in order:
                for load in ("128/128", "4096/128", "1024/512", "mixed"):
                    for c in (1, 4, 8):
                        yield ("gate5", "G3+G4", budget, rep, arm, load, c, "", "", "")
    for kib in (4, 64, 256, 1024, 4096, 16384, 24576, 32768, 65536, 135168, 262144, 524288):
        for phase in ("cold", "first_after_handshake", "hot"):
            yield ("nixl_A", "preflight", "", "", phase, "", 1, kib, 1, "contiguous")
    for kib, counts in [(24576, (1, 12, 24, 96)), (135168, (1, 12, 66, 132, 528))]:
        for count in counts:
            layouts = ["contiguous"]
            if count > 1:
                layouts += ["scattered_one_region", "scattered_8_regions"]
            if kib // count == 256:
                layouts.append("recorded_group_map")
            for layout in layouts:
                yield ("nixl_B", "map_capture" if layout == "recorded_group_map" else "preflight",
                       "", "", "hot", "", 1, kib, count, layout)
        for depth in (1, 2, 4, 8, 16, 32):
            yield ("nixl_D", "B+capacity", "", "", "independent_reads", "", depth,
                   kib, kib // 256, "recorded_group_map")
        for bg in ("idle", "P_compute", "D_compute", "both_compute"):
            yield ("nixl_F", "B+G4", "", "", bg, "", 1, kib, kib // 256, "recorded_group_map")


if __name__ == "__main__":
    path = Path(__file__).with_name("run-matrix.csv")
    rows = list(cells())
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["suite", "requires", "budget", "round", "arm_or_phase", "load",
                      "concurrency", "KiB_per_read", "descriptors_per_read", "layout"])
        out.writerows(rows)
    print(path, len(rows), "planned cells")
