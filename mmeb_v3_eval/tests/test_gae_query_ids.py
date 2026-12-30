import numpy as np

from eval import materialize_gae_scoring_view
from src.data.eval_dataset.gui_dataset import PHI3V, data_prepare


def test_gui_metadata_distinguishes_zero_from_missing():
    batch = {
        "qry_id": [0, None], "qry_text": ["q", "q"], "qry_image_path": [[], []],
        "pos_text": ["a", "a"], "pos_image_path": [[], []], "pos_id": ["a", "a"],
        "retrieval_type": ["gui", "gui"],
    }
    data = data_prepare(batch, model_backbone=PHI3V, image_resolution=None, image_root="")
    assert [info["qry_id"] for info in data["dataset_infos"]] == ["0", ""]


def test_zero_query_id_is_deduplicated_and_excluded_from_candidates():
    queries, infos, candidates = materialize_gae_scoring_view(
        np.array([[1], [2], [3], [4]]),
        [{"qry_id": 0}, {"qry_id": "0"}, {"qry_id": ""}, {}],
        {"0": np.array([9]), "a": np.array([5])},
        "GAE-test",
    )
    assert queries.tolist() == [[9], [3], [4]]
    assert [info["qry_id"] for info in infos] == ["0", "GAE-test_qry_2", "GAE-test_qry_3"]
    assert list(candidates) == ["a"]
