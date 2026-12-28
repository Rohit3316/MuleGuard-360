from muleguard.config import settings


def test_application_name():
    assert settings.app_name == "MuleGuard 360"


def test_environment():
    assert settings.environment == "development"


def test_configuration_loaded():
    assert settings is not None
