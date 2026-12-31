import json

import numpy as np
import pytest

from Experiment1.noise import class_vectors, rank_disagreements, read_annotations, save_results
from Experiment1.verify import verify


def test_real_and_sample_fields(tmp_path):
    path = tmp_path / "infos.json"
    path.write_text(
        json.dumps(
            [
                {"filename": "a.jpg", "annotation_cls": "apple"},
                {"image_name": "b.jpg", "label": "pear"},
            ]
        )
    )
    assert read_annotations(path) == [("a.jpg", "apple"), ("b.jpg", "pear")]


@pytest.mark.parametrize("name", ["../img.jpg", "sub/img.jpg", "", "taken.jpg"])
def test_reject_bad_annotations(tmp_path, name):
    path = tmp_path / "infos.json"
    path.write_text(
        json.dumps([{"filename": n, "annotation_cls": "desk"} for n in [name, "taken.jpg"]])
    )
    with pytest.raises(ValueError):
        read_annotations(path)


def test_class_vectors_keep_aliases():
    class Encoder:
        def text(self, prompts):
            assert "organ" in prompts
            assert "organ, pipe organ" in prompts
            return np.asarray([[1, 0], [0, 1]] * (len(prompts) // 2))

    out = class_vectors(Encoder(), ["organ, pipe organ", "switch"])
    np.testing.assert_allclose(out, np.eye(2))


def test_ranking_is_gap_not_largest_score(tmp_path):
    scores = np.array([[0.64, 0.66], [0.24, 0.55], [0.80, 0.20]])
    names = [("b.jpg", "cat"), ("a.jpg", "cat"), ("x.jpg", "cat")]
    result = rank_disagreements(names, ["cat", "dog"], scores)
    assert [r["filename"] for r in result] == ["a.jpg", "b.jpg"]
    assert result[0]["gap"] == pytest.approx(0.31)
    save_results(result, 1, tmp_path)
    assert json.loads((tmp_path / "noisy_labels.json").read_text()) == [
        {"filename": "a.jpg", "true_label": "dog"}
    ]
    with pytest.raises(ValueError):
        save_results(result, 3, tmp_path)


def test_verification_separates_detection_and_correction():
    classes = {"0": ["n001", "screen"], "1": ["n002", "pipe_organ"]}
    annotations = [
        {"filename": "n001_0.jpg", "annotation_cls": "screen"},
        {"filename": "n002_0.jpg", "annotation_cls": "organ, pipe organ"},
        {"filename": "n002_1.jpg", "annotation_cls": "screen"},
    ]
    preds = [{"filename": "n002_1.jpg", "true_label": "mirror"}]
    out = verify(annotations, preds, classes)
    assert out["matched_files"] == 1 and out["matched_labels"] == 0
    assert out["different_labels"] == ["n002_1.jpg"]
