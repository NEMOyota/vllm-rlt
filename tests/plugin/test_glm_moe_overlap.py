"""Task-window checks on genuine units with duplicate and nested events."""

import pytest

from benchmarks.glm_moe_overlap import summarize

HEADER = "Device ID,Stream ID,Task Name,Task Type,Start Time(us),Duration(us)\n"


def test_cross_stream_measurement(tmp_path):
    csv = tmp_path / "tasks.csv"
    csv.write_text(
        HEADER
        + """0,1,AllToAllV,HCCL,10,10
0,1,AllToAllV,HCCL,10,10
0,2,expert,AI_CORE,11,5
0,3,matmul,AI_VECTOR_CORE,12,5
0,1,serialize,AI_CORE,16,4
1,1,HcomReduceScatter,OTHER,11,7
2,2,expert,AI_CORE,10,8
0,3,wait,NOTIFY,13,3
0,3,broken,AI_CORE,nan,4
"""
    )
    result = summarize(csv)
    assert result["malformed"] == result["ignored"] == 1
    assert result["devices"]["0"] == {
        "tasks": 5,
        "communication_us": 10,
        "compute_us": 9,
        "cross_stream_us": 6,
        "communication_overlap_fraction": 0.6,
    }
    for device in ("1", "2"):
        assert result["devices"][device]["communication_overlap_fraction"] is None
    assert summarize(csv, start=14, end=19)["devices"]["0"]["cross_stream_us"] == 3
    with pytest.raises(ValueError, match="window"):
        summarize(csv, start=12, end=8)


def test_stream_safety_and_units(tmp_path):
    csv = tmp_path / "task_time.csv"
    data = HEADER + "0,2,HcomAllReduce,OTHER,0,1\n0,2,mm,AI_CORE,0,1\n"
    csv.write_text(data.replace("us", "μs"))
    assert summarize(csv)["devices"]["0"]["cross_stream_us"] == 0
    csv.write_text(data.replace("us", "ms"))
    with pytest.raises(ValueError, match="column"):
        summarize(csv)
