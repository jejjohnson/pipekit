"""`pipekit_train.JSONLWriter` is the pipekit-experiment writer, re-exported."""

from __future__ import annotations

import pipekit_experiment
import pipekit_train
from pipekit_train.loop import JSONLWriter as LoopJSONLWriter


def test_jsonl_writer_is_a_re_export_of_pipekit_experiment():
    assert pipekit_train.JSONLWriter is pipekit_experiment.JSONLWriter
    assert LoopJSONLWriter is pipekit_experiment.JSONLWriter
