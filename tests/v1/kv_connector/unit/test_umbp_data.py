# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from array import array

from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import RequestTracker


def test_request_tracker_keeps_packed_blocks_across_full_and_delta_updates():
    tracker = RequestTracker()
    original = (array("i", [1, 2]),)
    tracker.replace_blocks(original)
    tracker.update_blocks((array("i", [1, 2, 3]),))
    tracker.update_blocks(([3],))
    tracker.update_blocks((array("i", [4]),))

    assert tracker.block_ids == (array("i", [1, 2, 3, 4]),)
    assert original == (array("i", [1, 2]),)
