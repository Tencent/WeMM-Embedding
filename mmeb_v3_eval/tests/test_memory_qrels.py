import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("extension", ["tsv", "jsonl"])
def test_only_positive_finite_memory_labels_are_loaded(tmp_path, monkeypatch, extension):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from src.data.eval_dataset.memory_retrieval_dateset import _load_qrels

    path = tmp_path / f"qrels.{extension}"
    scores = ["bad", "NaN", "inf", "-1", "0", "2.5"]
    if extension == "tsv":
        rows = ["query-id\tcorpus-id\tscore"]
        rows.extend(f"q\tQ0\td{i}\t{s}" for i, s in enumerate(scores))
        rows.append("q\td6\t1")
    else:
        rows = [
            json.dumps({"qid": "q", "doc_id": f"d{i}", "score": s})
            for i, s in enumerate(scores)
        ]
        rows.append(json.dumps({"qid": "q", "doc_id": "d6"}))
    path.write_text("\n".join(rows), encoding="utf-8")
    assert _load_qrels(str(path)) == {"q": {"d5": 2.5, "d6": 1.0}}
