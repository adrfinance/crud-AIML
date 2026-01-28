"""
Flask CRUD application for managing banks using SQLAlchemy.

The code is written to be compatible with Microsoft SQL Server via SQLAlchemy.
In development / tests we can also use SQLite for simplicity.
"""

from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask import abort
from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.orm import declarative_base, sessionmaker, scoped_session
import os

# -----------------------------------------------------------------------------
# Database configuration
# -----------------------------------------------------------------------------

# For real SQL Server, set the DATABASE_URL environment variable, e.g.:
# mssql+pyodbc://username:password@SERVER_NAME/DB_NAME?driver=ODBC+Driver+17+for+SQL+Server
#
# For quick local testing, we default to a SQLite database file.
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///banks.db")

engine = create_engine(DATABASE_URL, echo=False, future=True)
SessionLocal = scoped_session(sessionmaker(bind=engine, autoflush=False, autocommit=False))
Base = declarative_base()


class Bank(Base):
    """
    SQLAlchemy model representing a bank.

    Columns:
    - id: primary key
    - name: name of the bank
    - location: location of the bank
    """

    __tablename__ = "banks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    location = Column(String(255), nullable=False)


def init_db():
    """
    Create all database tables if they do not exist.
    """
    Base.metadata.create_all(bind=engine)


def create_app():
    """
    Flask application factory.
    """
    app = Flask(__name__)
    # Secret key is required for flashing messages.
    app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "dev-secret-key")

    # Ensure DB tables exist.
    init_db()

    # -------------------------------------------------------------------------
    # Helper: get DB session per request
    # -------------------------------------------------------------------------

    @app.before_request
    def create_session():
        """
        Before each request, ensure a database session is available.
        """
        request.db = SessionLocal()

    @app.teardown_request
    def remove_session(exception=None):
        """
        After each request, close and remove the database session.
        """
        db = getattr(request, "db", None)
        if db is not None:
            if exception:
                db.rollback()
            db.close()
            SessionLocal.remove()

    # -------------------------------------------------------------------------
    # HTML routes (CRUD with simple forms and pages)
    # -------------------------------------------------------------------------

    @app.route("/")
    def index():
        """
        Redirect to the list of banks.
        """
        return redirect(url_for("list_banks"))

    @app.route("/banks")
    def list_banks():
        """
        Display a list of all banks.
        """
        banks = request.db.query(Bank).all()
        return render_template("banks_list.html", banks=banks)

    @app.route("/banks/<int:bank_id>")
    def bank_detail(bank_id: int):
        """
        Display details for a specific bank.
        """
        bank = request.db.get(Bank, bank_id)
        if not bank:
            abort(404)
        return render_template("bank_detail.html", bank=bank)

    @app.route("/banks/new", methods=["GET", "POST"])
    def create_bank():
        """
        Create a new bank record.

        GET: display a form.
        POST: create the bank in the database.
        """
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            location = request.form.get("location", "").strip()

            # Basic validation: both fields must be non-empty.
            if not name or not location:
                flash("Name and location are required.", "error")
                return render_template("bank_form.html", bank=None)

            new_bank = Bank(name=name, location=location)
            request.db.add(new_bank)
            request.db.commit()
            flash("Bank created successfully.", "success")
            return redirect(url_for("list_banks"))

        return render_template("bank_form.html", bank=None)

    @app.route("/banks/<int:bank_id>/edit", methods=["GET", "POST"])
    def update_bank(bank_id: int):
        """
        Update an existing bank.
        """
        bank = request.db.get(Bank, bank_id)
        if not bank:
            abort(404)

        if request.method == "POST":
            name = request.form.get("name", "").strip()
            location = request.form.get("location", "").strip()
            if not name or not location:
                flash("Name and location are required.", "error")
                return render_template("bank_form.html", bank=bank)

            bank.name = name
            bank.location = location
            request.db.commit()
            flash("Bank updated successfully.", "success")
            return redirect(url_for("bank_detail", bank_id=bank.id))

        return render_template("bank_form.html", bank=bank)

    @app.route("/banks/<int:bank_id>/delete", methods=["POST"])
    def delete_bank(bank_id: int):
        """
        Delete a bank.
        """
        bank = request.db.get(Bank, bank_id)
        if not bank:
            abort(404)

        request.db.delete(bank)
        request.db.commit()
        flash("Bank deleted successfully.", "success")
        return redirect(url_for("list_banks"))

    # -------------------------------------------------------------------------
    # JSON REST API routes
    # -------------------------------------------------------------------------

    @app.route("/api/banks", methods=["GET"])
    def api_list_banks():
        """
        Return all banks as JSON.
        """
        banks = request.db.query(Bank).all()
        data = [{"id": b.id, "name": b.name, "location": b.location} for b in banks]
        return jsonify(data)

    @app.route("/api/banks/<int:bank_id>", methods=["GET"])
    def api_get_bank(bank_id: int):
        """
        Return a single bank as JSON.
        """
        bank = request.db.get(Bank, bank_id)
        if not bank:
            return jsonify({"error": "Bank not found"}), 404
        return jsonify({"id": bank.id, "name": bank.name, "location": bank.location})

    @app.route("/api/banks", methods=["POST"])
    def api_create_bank():
        """
        Create a new bank via JSON.
        Expected payload: {"name": "...", "location": "..."}
        """
        payload = request.get_json(force=True, silent=True) or {}
        name = (payload.get("name") or "").strip()
        location = (payload.get("location") or "").strip()
        if not name or not location:
            return jsonify({"error": "name and location are required"}), 400

        bank = Bank(name=name, location=location)
        request.db.add(bank)
        request.db.commit()
        return jsonify({"id": bank.id, "name": bank.name, "location": bank.location}), 201

    @app.route("/api/banks/<int:bank_id>", methods=["PUT", "PATCH"])
    def api_update_bank(bank_id: int):
        """
        Update an existing bank via JSON.
        """
        bank = request.db.get(Bank, bank_id)
        if not bank:
            return jsonify({"error": "Bank not found"}), 404

        payload = request.get_json(force=True, silent=True) or {}
        name = payload.get("name")
        location = payload.get("location")
        if name is not None:
            bank.name = name.strip()
        if location is not None:
            bank.location = location.strip()

        request.db.commit()
        return jsonify({"id": bank.id, "name": bank.name, "location": bank.location})

    @app.route("/api/banks/<int:bank_id>", methods=["DELETE"])
    def api_delete_bank(bank_id: int):
        """
        Delete a bank via JSON.
        """
        bank = request.db.get(Bank, bank_id)
        if not bank:
            return jsonify({"error": "Bank not found"}), 404

        request.db.delete(bank)
        request.db.commit()
        return jsonify({"message": "Bank deleted"}), 200

    return app


if __name__ == "__main__":
    # Running the app directly for local development.
    flask_app = create_app()
    flask_app.run(debug=True)

