"""
Unit tests for configuration module
"""
import pytest
import os
from src.core.config import (
    APIConfig, UIConfig, ErrorHandlingConfig,
    LoggingConfig, StorageConfig, AppConfig,
    get_config, check_environment
)


class TestAPIConfig:
    """Tests for APIConfig class"""

    def test_api_config_with_valid_key(self, mock_env_vars):
        """Test APIConfig initialization with valid API key"""
        config = APIConfig()
        assert config.gemini_api_key == "test_api_key_12345"
        assert config.gemini_model == "gemini-1.5-flash"
        assert config.max_retries == 3

    def test_api_config_without_key_raises_error(self, monkeypatch):
        """Test APIConfig raises error without API key"""
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            APIConfig()


class TestUIConfig:
    """Tests for UIConfig class"""

    def test_ui_config_defaults(self):
        """Test UIConfig default values"""
        config = UIConfig()
        assert config.window_width == 1400
        assert config.window_height == 900
        assert config.theme in ["dark", "light", "system"]

    def test_ui_config_from_env(self, monkeypatch):
        """Test UIConfig from environment variables"""
        monkeypatch.setenv("WINDOW_WIDTH", "1600")
        monkeypatch.setenv("WINDOW_HEIGHT", "1000")
        monkeypatch.setenv("THEME", "light")

        config = UIConfig()
        assert config.window_width == 1600
        assert config.window_height == 1000
        assert config.theme == "light"


class TestStorageConfig:
    """Tests for StorageConfig class"""

    def test_storage_config_creates_directories(self, temp_data_dir, monkeypatch):
        """Test that StorageConfig creates required directories"""
        monkeypatch.setenv("DATA_DIR", str(temp_data_dir))

        config = StorageConfig()
        assert config.data_dir.exists()
        assert config.sessions_dir.exists()
        assert config.history_dir.exists()
        assert config.logs_dir.exists()


class TestAppConfig:
    """Tests for AppConfig class"""

    def test_app_config_initialization(self, mock_env_vars, temp_data_dir, monkeypatch):
        """Test AppConfig full initialization"""
        monkeypatch.setenv("DATA_DIR", str(temp_data_dir))

        config = AppConfig()
        assert config.app_name == "AI Stock Chart Assistant"
        assert config.version is not None
        assert config.api is not None
        assert config.ui is not None
        assert config.storage is not None

    def test_app_config_validation(self, mock_env_vars, temp_data_dir, monkeypatch):
        """Test AppConfig validation"""
        monkeypatch.setenv("DATA_DIR", str(temp_data_dir))

        config = AppConfig()
        assert config.validate_configuration() is True


class TestConfigFunctions:
    """Tests for module-level functions"""

    def test_get_config_singleton(self, mock_env_vars):
        """Test that get_config returns singleton instance"""
        config1 = get_config()
        config2 = get_config()
        assert config1 is config2

    def test_check_environment_with_key(self, mock_env_vars):
        """Test check_environment with valid environment"""
        assert check_environment() is True

    def test_check_environment_without_key(self, monkeypatch):
        """Test check_environment without API key"""
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        assert check_environment() is False
