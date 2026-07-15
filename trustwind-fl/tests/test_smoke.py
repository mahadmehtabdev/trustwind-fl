from src.data_generator import make_federated_dataset
from src.preprocess import split_by_client


def test_dataset_generation():
    df = make_federated_dataset(clients=3, n_samples=50, seed=1)
    assert len(df) == 150
    assert "fault_label" in df.columns
    assert df["client_id"].nunique() == 3


def test_client_split():
    df = make_federated_dataset(clients=3, n_samples=10, seed=1)
    clients = split_by_client(df)
    assert set(clients.keys()) == {0, 1, 2}
