"""
PyTest test suite for the Flask CRUD application.

We test:
- HTML routes (status codes and basic content)
- JSON API routes for full CRUD behaviour
"""

import os
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import create_app, Base, Bank


@pytest.fixture
def app(tmp_path):
    """
    Create a new Flask app and SQLite database for each test run.
    We use SQLite for unit tests to keep them isolated and fast.
    """
    test_db_path = tmp_path / "test.db"
    test_db_url = f"sqlite:///{test_db_path}"

    # Override the DATABASE_URL environment variable just for this test app.
    os.environ["DATABASE_URL"] = test_db_url

    app = create_app()
    app.config.update({"TESTING": True})

    # Ensure fresh DB schema.
    engine = create_engine(test_db_url, future=True)
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    yield app


@pytest.fixture
def client(app):
    """Flask test client."""
    return app.test_client()


def test_index_redirects_to_banks(client):
    """Root URL should redirect to /banks."""
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (301, 302)
    assert "/banks" in response.headers["Location"]


def test_create_and_list_banks_html(client):
    """Create a bank through the HTML form and verify it appears in the list."""
    # Create via POST to /banks/new
    response = client.post(
        "/banks/new",
        data={"name": "Test Bank", "location": "Test City"},
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert b"Bank created successfully" in response.data
    assert b"Test Bank" in response.data


def test_bank_detail_page(client):
    """Create a bank via API and then view details page."""
    # Create via API
    res = client.post("/api/banks", json={"name": "Detail Bank", "location": "Detail City"})
    assert res.status_code == 201
    bank_id = res.get_json()["id"]

    # Detail page should show bank name and location
    response = client.get(f"/banks/{bank_id}")
    assert response.status_code == 200
    body = response.data.decode("utf-8")
    assert "Detail Bank" in body
    assert "Detail City" in body


def test_api_crud_flow(client):
    """Full JSON CRUD workflow using the API routes."""
    # Create
    res_create = client.post("/api/banks", json={"name": "API Bank", "location": "API City"})
    assert res_create.status_code == 201
    created = res_create.get_json()
    bank_id = created["id"]

    # Read all
    res_list = client.get("/api/banks")
    assert res_list.status_code == 200
    banks = res_list.get_json()
    assert any(b["id"] == bank_id for b in banks)

    # Read single
    res_get = client.get(f"/api/banks/{bank_id}")
    assert res_get.status_code == 200
    bank = res_get.get_json()
    assert bank["name"] == "API Bank"

    # Update
    res_update = client.put(
        f"/api/banks/{bank_id}",
        json={"name": "Updated API Bank", "location": "Updated City"},
    )
    assert res_update.status_code == 200
    updated = res_update.get_json()
    assert updated["name"] == "Updated API Bank"
    assert updated["location"] == "Updated City"

    # Delete
    res_delete = client.delete(f"/api/banks/{bank_id}")
    assert res_delete.status_code == 200

    # Ensure it is gone
    res_get_deleted = client.get(f"/api/banks/{bank_id}")
    assert res_get_deleted.status_code == 404

