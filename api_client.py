"""
Simple Python program that interacts with the Flask REST API using the requests library.

This script demonstrates:
- Creating a new bank (POST)
- Listing banks (GET)
- Fetching a single bank (GET)
- Updating a bank (PUT)
- Deleting a bank (DELETE)
"""

import requests

BASE_URL = "http://127.0.0.1:5000/api"


def create_bank(name: str, location: str) -> dict:
    """Send a POST request to create a new bank."""
    response = requests.post(f"{BASE_URL}/banks", json={"name": name, "location": location})
    response.raise_for_status()
    return response.json()


def list_banks() -> list:
    """Send a GET request to retrieve all banks."""
    response = requests.get(f"{BASE_URL}/banks")
    response.raise_for_status()
    return response.json()


def get_bank(bank_id: int) -> dict:
    """Send a GET request to retrieve a specific bank by ID."""
    response = requests.get(f"{BASE_URL}/banks/{bank_id}")
    response.raise_for_status()
    return response.json()


def update_bank(bank_id: int, name: str, location: str) -> dict:
    """Send a PUT request to update an existing bank."""
    response = requests.put(
        f"{BASE_URL}/banks/{bank_id}",
        json={"name": name, "location": location},
    )
    response.raise_for_status()
    return response.json()


def delete_bank(bank_id: int) -> dict:
    """Send a DELETE request to remove a bank."""
    response = requests.delete(f"{BASE_URL}/banks/{bank_id}")
    response.raise_for_status()
    return response.json()


def demo_sequence():
    """
    Run a small demo sequence calling all CRUD endpoints.

    Make sure the Flask app is running before executing this script.
    """
    print("Creating bank via API...")
    created = create_bank("Demo Bank", "Demo City")
    print("Created:", created)

    bank_id = created["id"]

    print("\nListing banks...")
    print(list_banks())

    print(f"\nFetching bank {bank_id}...")
    print(get_bank(bank_id))

    print(f"\nUpdating bank {bank_id}...")
    updated = update_bank(bank_id, "Updated Demo Bank", "Updated City")
    print("Updated:", updated)

    print(f"\nDeleting bank {bank_id}...")
    print(delete_bank(bank_id))

    print("\nFinal list of banks:")
    print(list_banks())


if __name__ == "__main__":
    demo_sequence()

