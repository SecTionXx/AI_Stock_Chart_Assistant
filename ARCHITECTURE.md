# AI Stock Chart Assistant - Architecture Documentation

## Table of Contents
1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [Core Components](#core-components)
4. [Design Patterns](#design-patterns)
5. [Data Flow](#data-flow)
6. [Error Handling Strategy](#error-handling-strategy)
7. [Security Considerations](#security-considerations)
8. [Performance Optimizations](#performance-optimizations)
9. [Testing Strategy](#testing-strategy)
10. [Future Extensibility](#future-extensibility)

---

## Overview

The AI Stock Chart Assistant is a production-ready desktop application that leverages Google's Gemini Vision API to analyze stock charts. The application is built with Python using a modular, maintainable architecture that emphasizes reliability, user experience, and extensibility.

### Key Characteristics
- **Modular Design**: Clear separation of concerns across core, GUI, and utility modules
- **Production-Ready**: Comprehensive error handling, logging, and monitoring
- **Thread-Safe**: Proper synchronization for concurrent operations
- **Testable**: Designed with testability in mind using dependency injection patterns
- **Extensible**: Plugin-ready architecture for future enhancements

---

## System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   User Interface Layer                   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │ Main Window  │  │  Components  │  │  Status Bar  │  │
│  │  (GTK/CTk)   │  │  (Panels)    │  │  (Monitor)   │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                   Business Logic Layer                   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │   Analyzer   │  │ Error Handler│  │ Config Mgr   │  │
│  │  (Core Logic)│  │  (Recovery)  │  │  (Settings)  │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                    Service Layer                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │ API Client   │  │Image Handler │  │Session State │  │
│  │ (Gemini)     │  │ (Processing) │  │ (Persistence)│  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                    External Services                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │ Gemini API   │  │ File System  │  │  Logging     │  │
│  │ (Analysis)   │  │  (Storage)   │  │  (Monitoring)│  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### Directory Structure

```
AI_Stock_Chart_Assistant/
├── src/                          # Source code
│   ├── core/                     # Core business logic
│   │   ├── analyzer.py           # AI analysis engine
│   │   ├── config.py             # Configuration management
│   │   └── error_handler.py      # Error handling & recovery
│   ├── gui/                      # User interface
│   │   ├── main_window.py        # Main application window
│   │   └── components/           # UI components
│   │       ├── image_panel.py    # Image upload & display
│   │       ├── analysis_panel.py # Results display
│   │       ├── history_panel.py  # History & settings
│   │       └── status_bar.py     # Status monitoring
│   └── utils/                    # Utility modules
│       ├── api_client.py         # API communication
│       └── image_handler.py      # Image processing
├── data/                         # Application data
│   ├── sessions/                 # Session recovery files
│   ├── history/                  # Analysis history
│   ├── logs/                     # Application logs
│   └── exports/                  # Exported reports
├── tests/                        # Test suite
│   ├── unit/                     # Unit tests
│   └── integration/              # Integration tests
├── legacy/                       # Archived legacy code
├── main.py                       # Application entry point
└── requirements_new.txt          # Dependencies
```

---

## Core Components

### 1. Analyzer Module (`src/core/analyzer.py`)

**Purpose**: Orchestrates AI-powered stock chart analysis using Gemini Vision API.

**Key Responsibilities**:
- Image encoding and preparation for API
- Analysis request construction with structured prompts
- Response parsing and formatting
- Rate limiting and request throttling
- Result caching and optimization

**Design Pattern**: Singleton pattern for global analyzer instance

**Key Methods**:
```python
- analyze_chart(image_path: str) -> Dict[str, Any]
- test_api_connection() -> Tuple[bool, str]
- _encode_image(image_path: str) -> str
- _create_analysis_prompt() -> str
```

**Thread Safety**: Uses rate limiting with time-based checks

---

### 2. Error Handler Module (`src/core/error_handler.py`)

**Purpose**: Comprehensive error handling with categorization, recovery, and user guidance.

**Key Classes**:

#### `ErrorCategory` (Enum)
- NETWORK_ERROR
- API_ERROR
- API_RATE_LIMIT
- API_AUTHENTICATION
- FILE_ERROR
- FILE_VALIDATION
- FILE_SIZE
- SYSTEM_RESOURCE
- USER_INPUT
- VALIDATION_ERROR
- UNKNOWN

#### `ErrorSeverity` (Enum)
- LOW
- MEDIUM
- HIGH
- CRITICAL

#### `ErrorHandler` (Main Class)
Handles all application errors with sophisticated recovery strategies.

**Key Features**:
- **Error Classification**: Automatic categorization of exceptions
- **Retry Logic**: Exponential backoff with configurable attempts
- **Session Recovery**: Auto-save and restore application state
- **Health Monitoring**: Periodic connection and system health checks
- **Thread Safety**: Protected error_history with `threading.Lock`

**Key Methods**:
```python
- handle_error(error: Exception, context: str) -> ErrorInfo
- classify_error(error: Exception, context: str) -> ErrorCategory
- get_error_summary() -> Dict[str, Any]
- clear_error_history() -> None
```

**Thread Safety Implementation**:
```python
# Thread-safe error history access
with self.error_history_lock:
    self.error_history.append(error_info)
```

---

### 3. Configuration Module (`src/core/config.py`)

**Purpose**: Centralized configuration management with environment variable support.

**Configuration Classes**:

#### `APIConfig`
- Gemini API key management
- Model selection
- Retry policies
- Rate limiting settings

#### `UIConfig`
- Window dimensions
- Theme preferences
- File size limits
- Supported formats

#### `LoggingConfig`
- Log levels
- File rotation
- Structured logging
- Output formats

#### `StorageConfig`
- Data directories
- Session storage
- History retention
- Export paths

#### `AppConfig` (Master Config)
Aggregates all configuration classes with validation.

**Design Pattern**: Singleton pattern with lazy initialization

**Environment Variables**:
```
GEMINI_API_KEY          # Required - API authentication
LOG_LEVEL              # INFO, DEBUG, WARNING, ERROR
DATA_DIR               # ./data (default)
WINDOW_WIDTH           # 1400 (default)
WINDOW_HEIGHT          # 900 (default)
THEME                  # dark/light/system
MAX_IMAGE_SIZE         # 20MB (default)
```

---

### 4. Image Handler Module (`src/utils/image_handler.py`)

**Purpose**: Image validation, processing, and optimization.

**Key Responsibilities**:
- Image format validation
- File size checking
- Image enhancement (contrast, sharpness)
- Thumbnail generation
- Dimension optimization

**Supported Formats**: PNG, JPG, JPEG, GIF, BMP

**Key Methods**:
```python
- validate_image(image_path: str) -> Tuple[bool, str]
- enhance_image(image_path: str) -> str
- create_thumbnail(image_path: str, size: Tuple[int, int]) -> str
- get_image_info(image_path: str) -> Dict[str, Any]
```

---

### 5. API Client Module (`src/utils/api_client.py`)

**Purpose**: Manages communication with Google Gemini API.

**Key Responsibilities**:
- API authentication
- Request construction and sending
- Response handling and parsing
- Connection health monitoring
- Automatic reconnection

**Key Features**:
- Connection pooling
- Retry mechanisms with tenacity
- Rate limiting compliance
- Health monitoring thread

**Key Methods**:
```python
- send_request(payload: Dict) -> Dict
- test_connection() -> Tuple[bool, str]
- start_monitoring() -> None
- stop_monitoring() -> None
```

---

### 6. GUI Components (`src/gui/`)

**Purpose**: User interface built with CustomTkinter.

#### `MainWindow` (`main_window.py`)
- Main application window
- Layout management
- Event coordination
- Keyboard shortcuts

#### `ImagePanel` (`components/image_panel.py`)
- Image upload and display
- Drag-and-drop support
- Thumbnail preview
- File browser integration

#### `AnalysisPanel` (`components/analysis_panel.py`)
- Analysis results display
- Formatted markdown rendering
- Copy/export functionality
- Real-time updates

#### `HistoryPanel` (`components/history_panel.py`)
- Analysis history list
- Search and filter
- History management
- Settings interface

#### `StatusBar` (`components/status_bar.py`)
- Connection status indicator
- Progress monitoring
- System health display
- Quick actions

---

## Design Patterns

### 1. Singleton Pattern
**Used In**: Analyzer, ErrorHandler, Config, API Client

**Rationale**: Ensures single instance of critical components with global access.

**Implementation**:
```python
_instance = None

def get_analyzer():
    global _instance
    if _instance is None:
        _instance = StockChartAnalyzer()
    return _instance
```

### 2. Factory Pattern
**Used In**: Configuration creation, Error info generation

**Rationale**: Centralizes object creation with validation.

### 3. Observer Pattern
**Used In**: GUI event handling, Status updates

**Rationale**: Loose coupling between UI and business logic.

### 4. Context Manager Pattern
**Used In**: SafeOperation, File handling

**Rationale**: Automatic resource cleanup and error handling.

**Implementation**:
```python
with SafeOperation("Analysis") as op:
    result = analyzer.analyze_chart(image_path)
```

### 5. Decorator Pattern
**Used In**: Error handling, Retry logic, Logging

**Rationale**: Cross-cutting concerns without modifying core logic.

**Implementation**:
```python
@retry(stop=stop_after_attempt(3), wait=wait_exponential())
def api_call():
    pass
```

### 6. Strategy Pattern
**Used In**: Error recovery strategies

**Rationale**: Different recovery approaches based on error type.

---

## Data Flow

### Analysis Workflow

```
1. User Action
   ↓
2. Image Selection (ImagePanel)
   ↓
3. Image Validation (ImageHandler)
   ↓
4. Image Enhancement (ImageHandler)
   ↓
5. Analysis Request (Analyzer)
   ↓
6. API Communication (APIClient)
   ↓
7. Response Processing (Analyzer)
   ↓
8. Result Display (AnalysisPanel)
   ↓
9. History Storage (SessionState)
   ↓
10. Status Update (StatusBar)
```

### Error Handling Flow

```
1. Exception Raised
   ↓
2. ErrorHandler.handle_error()
   ↓
3. Error Classification
   ↓
4. Severity Assessment
   ↓
5. Retry Decision
   │
   ├─> Retryable → Retry with Backoff
   │                ↓
   │                Success → Continue
   │                Failure → User Notification
   │
   └─> Non-Retryable → User Guidance
                       ↓
                       Session Save → Exit/Recover
```

---

## Error Handling Strategy

### Error Categories & Recovery

| Category | Severity | Retry Strategy | User Action |
|----------|----------|----------------|-------------|
| Network Error | Medium | Exponential backoff (3 attempts) | Check connection |
| API Rate Limit | Low | Wait + retry (5 attempts) | Wait or upgrade quota |
| API Authentication | High | No retry | Check API key |
| File Validation | Low | No retry | Select valid file |
| System Resource | High | No retry | Free resources |

### Retry Configuration

```python
# Exponential backoff formula
wait_time = base_delay * (2 ** attempt_number)

# Example:
# Attempt 1: 1s
# Attempt 2: 2s
# Attempt 3: 4s
# Attempt 4: 8s
```

### Session Recovery

**Auto-Save Triggers**:
- Before critical operations
- Every 5 minutes (background)
- On error occurrence
- On application close

**Recovery State**:
```json
{
  "image_path": "/path/to/image.png",
  "analysis_result": "...",
  "timestamp": "2025-11-05T10:30:00",
  "settings": {...}
}
```

---

## Security Considerations

### 1. API Key Management
- **Storage**: Environment variables only (never in code)
- **Access**: Limited to API client module
- **Validation**: Checked on startup
- **Security**: Not logged or displayed

### 2. File Validation
- **Type checking**: Whitelist of allowed formats
- **Size limits**: Maximum 20MB
- **Content validation**: Image header verification
- **Path sanitization**: Prevents directory traversal

### 3. Data Privacy
- **Local Processing**: All analysis history stored locally
- **No Telemetry**: No user data sent to third parties
- **Secure Deletion**: Proper cleanup of temporary files

### 4. Error Messages
- **No Sensitive Data**: Errors don't expose system details
- **Sanitized Logs**: API keys and paths redacted
- **User-Friendly**: Technical details hidden from end users

---

## Performance Optimizations

### 1. Rate Limiting
- **Implementation**: Token bucket algorithm
- **Limit**: 60 requests per 60 seconds
- **Overflow**: Queued with exponential backoff

### 2. Caching
- **Image Thumbnails**: Cached to avoid regeneration
- **Analysis Results**: Cached with timestamp
- **Configuration**: Singleton instances

### 3. Async Operations
- **Health Monitoring**: Background thread
- **Auto-Save**: Non-blocking background saves
- **Image Loading**: Asynchronous with progress

### 4. Resource Management
- **Memory**: Images released after analysis
- **Connections**: Pooled and reused
- **Threads**: Limited pool size

---

## Testing Strategy

### Test Pyramid

```
        /\
       /  \
      / UI \          E2E Tests (Manual)
     /______\
    /        \
   / Integra  \      Integration Tests (pytest)
  /____________\
 /              \
/   Unit Tests   \   Unit Tests (pytest)
/__________________\
```

### Unit Tests (`tests/unit/`)
- **Coverage Target**: 80%+
- **Scope**: Individual functions and classes
- **Tools**: pytest, pytest-cov
- **Mocking**: Mock external dependencies

### Integration Tests (`tests/integration/`)
- **Scope**: Component interactions
- **Tools**: pytest with fixtures
- **Focus**: API integration, File operations

### Test Configuration
```ini
[pytest]
testpaths = tests
addopts = --cov=src --cov-report=html -v
markers =
    unit: Unit tests
    integration: Integration tests
    slow: Slow tests
    api: Requires API access
```

---

## Future Extensibility

### Plugin System (Planned)
```python
class AnalyzerPlugin:
    def process(self, image_path: str) -> Dict:
        pass

class CustomAnalyzer(AnalyzerPlugin):
    def process(self, image_path: str) -> Dict:
        # Custom analysis logic
        return results
```

### Export Formats
- Currently: Text, JSON
- Planned: PDF (reportlab), Excel, HTML

### Multi-Language Support
- Framework: gettext for i18n
- Languages: English (default), more planned

### Cloud Integration (Planned)
- Remote storage for history
- Team collaboration features
- Cloud backup of sessions

### Advanced Features (Roadmap)
- Batch processing
- Real-time data feeds
- Custom indicator overlays
- Portfolio tracking
- Alert notifications

---

## Conclusion

The AI Stock Chart Assistant architecture prioritizes:

1. **Reliability**: Comprehensive error handling and recovery
2. **Maintainability**: Clean modular design with clear separation
3. **Testability**: Injectable dependencies and isolated components
4. **Performance**: Caching, rate limiting, and async operations
5. **Security**: Proper key management and data privacy
6. **Extensibility**: Plugin-ready architecture for future growth

This architecture provides a solid foundation for a production-ready application while maintaining flexibility for future enhancements.

---

**Version**: 1.0
**Last Updated**: 2025-11-05
**Maintainer**: AI Development Team
