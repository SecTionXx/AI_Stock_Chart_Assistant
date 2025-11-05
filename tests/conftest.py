"""
Pytest configuration and fixtures for AI Stock Chart Assistant tests.
"""
import pytest
import os
import sys
from pathlib import Path

# Add src directory to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


@pytest.fixture
def temp_data_dir(tmp_path):
    """Create a temporary data directory for tests."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "sessions").mkdir()
    (data_dir / "history").mkdir()
    (data_dir / "logs").mkdir()
    (data_dir / "exports").mkdir()
    return data_dir


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Set up mock environment variables for testing."""
    monkeypatch.setenv("GEMINI_API_KEY", "test_api_key_12345")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("DATA_DIR", "./test_data")


@pytest.fixture
def sample_image_path(tmp_path):
    """Create a sample test image."""
    from PIL import Image, ImageDraw

    # Create a simple test chart image
    img = Image.new('RGB', (400, 300), color='white')
    draw = ImageDraw.Draw(img)

    # Draw a simple line chart
    points = [(50, 250), (100, 200), (150, 180), (200, 220), (250, 160)]
    draw.line(points, fill='blue', width=3)

    # Save to temp path
    image_path = tmp_path / "test_chart.png"
    img.save(image_path)

    return str(image_path)


@pytest.fixture
def mock_gemini_response():
    """Mock Gemini API response for testing."""
    class MockResponse:
        def __init__(self):
            self.text = """
            ## Technical Analysis

            **Trend:** Bullish
            **Support Level:** $150
            **Resistance Level:** $180

            The chart shows a clear upward trend with higher highs and higher lows.
            """

    return MockResponse()
