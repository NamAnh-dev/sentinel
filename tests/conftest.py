"""Dữ liệu và model giả dùng chung cho các test (không cần tải 1,35 GB dữ liệu thật)."""

import pytest

from src.demo_model import build_demo_bundle
from src.synthetic import make_fake_transactions


@pytest.fixture(scope="session")
def fake_transactions():
    return make_fake_transactions()


@pytest.fixture(scope="session")
def demo_bundle(fake_transactions):
    return build_demo_bundle(fake_transactions)
