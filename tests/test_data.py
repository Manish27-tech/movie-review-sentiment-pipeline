from __future__ import annotations

from src.data import dataset_summary, load_movie_reviews, save_dataset, split_data


def test_dataset_is_balanced(dataset):
    texts, target = dataset
    assert len(texts) == 2000
    assert target.value_counts().to_dict() == {0: 1000, 1: 1000}
    assert texts.str.len().min() > 0


def test_dataset_summary_has_expected_shape(dataset):
    summary = dataset_summary(*dataset)
    assert summary["rows"] == 2000
    assert summary["classes"] == 2
    assert summary["missing_text"] == 0
    assert len(summary["class_counts"]) == 2


def test_split_is_stratified(dataset):
    x_train, x_test, y_train, y_test = split_data(*dataset, test_size=0.2, random_state=3)
    assert len(x_train) == 1600
    assert len(x_test) == 400
    assert y_train.mean() == y_test.mean()


def test_save_and_load_round_trip(tmp_path):
    texts, target = load_movie_reviews()
    path = save_dataset(texts.head(20), target.head(20), tmp_path / "reviews.csv")
    loaded_texts, loaded_target = load_movie_reviews(path)
    assert len(loaded_texts) == 20
    assert list(loaded_target) == list(target.head(20))
