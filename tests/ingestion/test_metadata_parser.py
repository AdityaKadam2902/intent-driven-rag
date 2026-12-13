import pytest

from app.ingestion.loaders.metadata_parser import parse_allowed_roles


def test_parse_allowed_roles_defaults_to_all_when_omitted():
    assert parse_allowed_roles(None) == ["admin", "manager", "employee", "intern"]
    assert parse_allowed_roles("") == ["admin", "manager", "employee", "intern"]
    assert parse_allowed_roles([]) == ["admin", "manager", "employee", "intern"]


def test_parse_allowed_roles_normalizes_and_dedupes():
    assert parse_allowed_roles("Admin, manager ,MANAGER") == ["admin", "manager"]
    assert parse_allowed_roles(["intern", "Intern", "admin"]) == ["intern", "admin"]


def test_parse_allowed_roles_fails_closed_on_unknown_role():
    with pytest.raises(ValueError) as exc:
        parse_allowed_roles("admin, superuser")
    assert "superuser" in str(exc.value)
    assert "Valid roles" in str(exc.value)


def test_parse_allowed_roles_rejects_blank_explicit_value():
    with pytest.raises(ValueError):
        parse_allowed_roles(" , ")
