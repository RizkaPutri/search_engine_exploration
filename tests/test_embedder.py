import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock, patch
import numpy as np


def test_embed_texts_returns_list_of_vectors():
    from src.ingestion import embedder
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.1] * 1024])
    embedder._model = mock_model

    result = embedder.embed_texts(["Teks pertama"])

    assert isinstance(result, list)
    assert len(result) == 1
    assert len(result[0]) == 1024


def test_embed_texts_batches_large_input():
    from src.ingestion import embedder
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.1] * 1024] * 16)
    embedder._model = mock_model

    result = embedder.embed_texts(["text"] * 20, batch_size=16)

    assert mock_model.encode.call_count == 2
    assert len(result) == 20


def test_embed_query_returns_single_vector():
    from src.ingestion import embedder
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.5] * 1024])
    embedder._model = mock_model

    result = embedder.embed_query("query test")

    assert isinstance(result, list)
    assert len(result) == 1024
