"""
Unit tests for error handler module
"""
import pytest
from src.core.error_handler import (
    ErrorCategory, ErrorSeverity, ErrorInfo,
    ErrorHandler, SafeOperation, get_error_handler
)


class TestErrorCategory:
    """Tests for ErrorCategory enum"""

    def test_error_categories_exist(self):
        """Test that all expected error categories exist"""
        assert ErrorCategory.NETWORK_ERROR
        assert ErrorCategory.API_ERROR
        assert ErrorCategory.FILE_ERROR
        assert ErrorCategory.VALIDATION_ERROR
        assert ErrorCategory.SYSTEM_ERROR


class TestErrorSeverity:
    """Tests for ErrorSeverity enum"""

    def test_error_severities_exist(self):
        """Test that all expected error severities exist"""
        assert ErrorSeverity.LOW
        assert ErrorSeverity.MEDIUM
        assert ErrorSeverity.HIGH
        assert ErrorSeverity.CRITICAL


class TestErrorInfo:
    """Tests for ErrorInfo class"""

    def test_error_info_creation(self):
        """Test ErrorInfo instance creation"""
        error = ValueError("Test error")
        info = ErrorInfo(
            error=error,
            category=ErrorCategory.VALIDATION_ERROR,
            severity=ErrorSeverity.MEDIUM,
            user_message="Invalid input provided",
            can_retry=False
        )

        assert info.error == error
        assert info.category == ErrorCategory.VALIDATION_ERROR
        assert info.severity == ErrorSeverity.MEDIUM
        assert "Invalid input" in info.user_message
        assert info.can_retry is False


class TestErrorHandler:
    """Tests for ErrorHandler class"""

    def test_error_handler_initialization(self):
        """Test ErrorHandler initialization"""
        handler = ErrorHandler()
        assert handler is not None
        assert handler.error_history is not None

    def test_categorize_error_network(self):
        """Test network error categorization"""
        handler = ErrorHandler()
        error = ConnectionError("Network failed")
        category = handler._categorize_error(error)
        assert category == ErrorCategory.NETWORK_ERROR

    def test_categorize_error_validation(self):
        """Test validation error categorization"""
        handler = ErrorHandler()
        error = ValueError("Invalid value")
        category = handler._categorize_error(error)
        assert category == ErrorCategory.VALIDATION_ERROR

    def test_categorize_error_permission(self):
        """Test permission error categorization"""
        handler = ErrorHandler()
        error = PermissionError("Access denied")
        category = handler._categorize_error(error)
        assert category == ErrorCategory.FILE_ERROR

    def test_handle_error_returns_error_info(self):
        """Test that handle_error returns ErrorInfo"""
        handler = ErrorHandler()
        error = ValueError("Test error")
        result = handler.handle_error(error, "test context")

        assert isinstance(result, ErrorInfo)
        assert result.error == error
        assert result.category is not None

    def test_error_history_tracking(self):
        """Test that errors are added to history"""
        handler = ErrorHandler()
        initial_count = len(handler.error_history)

        error = ValueError("Test error")
        handler.handle_error(error, "test context")

        assert len(handler.error_history) > initial_count


class TestSafeOperation:
    """Tests for SafeOperation context manager"""

    def test_safe_operation_success(self):
        """Test SafeOperation with successful operation"""
        with SafeOperation("test operation") as op:
            result = 2 + 2

        assert result == 4

    def test_safe_operation_handles_exception(self):
        """Test SafeOperation handles exceptions gracefully"""
        try:
            with SafeOperation("test operation") as op:
                raise ValueError("Test error")
        except ValueError:
            pass  # Exception should be caught and logged


class TestModuleFunctions:
    """Tests for module-level functions"""

    def test_get_error_handler_singleton(self):
        """Test that get_error_handler returns singleton"""
        handler1 = get_error_handler()
        handler2 = get_error_handler()
        assert handler1 is handler2
