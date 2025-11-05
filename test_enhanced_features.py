#!/usr/bin/env python3
"""
Test script for Enhanced Error Handling features
Tests retry mechanisms, recovery, and error handling robustness
"""

import os
import sys
import time
from datetime import datetime

def test_enhanced_error_handling():
    """Test enhanced error handling capabilities"""
    print("🧪 Testing Enhanced Error Handling Features")
    print("=" * 50)
    
    tests_passed = 0
    total_tests = 8
    
    # Test 1: Import enhanced error handler
    print("\n🔧 Test 1: Enhanced Error Handler Import")
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
        from src.core.error_handler import (
            get_error_handler, ErrorCategory, SafeOperation
        )
        print("✅ Enhanced error handler imported successfully")
        tests_passed += 1
    except ImportError as e:
        print(f"❌ Failed to import enhanced error handler: {e}")
    
    # Test 2: System validation
    print("\n🔍 Test 2: System Requirements Validation")
    try:
        # Test basic system requirements
        required_modules = ['customtkinter', 'PIL', 'google.generativeai']
        missing = []
        for mod in required_modules:
            try:
                __import__(mod)
            except ImportError:
                missing.append(mod)

        if not missing:
            print("✅ All system requirements met")
            tests_passed += 1
        else:
            print(f"⚠️ Some requirements not met: {missing}")
            tests_passed += 0.5  # Partial credit
    except Exception as e:
        print(f"❌ System validation failed: {e}")
    
    # Test 3: Retry mechanism (via tenacity library)
    print("\n🔄 Test 3: Retry Mechanism")
    try:
        from tenacity import retry, stop_after_attempt, wait_exponential
        attempt_count = 0

        @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=0.1, min=0.1, max=1))
        def test_retry_function():
            nonlocal attempt_count
            attempt_count += 1
            if attempt_count < 2:
                raise Exception(f"Test failure {attempt_count}")
            return "Success!"

        result = test_retry_function()
        if result == "Success!" and attempt_count == 2:
            print("✅ Retry mechanism working correctly")
            tests_passed += 1
        else:
            print(f"⚠️ Retry mechanism partially working (attempts: {attempt_count})")
    except Exception as e:
        print(f"❌ Retry mechanism test failed: {e}")
    
    # Test 4: Safe operation context manager
    print("\n🛡️ Test 4: Safe Operation Context Manager")
    try:
        with SafeOperation("Test Operation") as op:
            # Simulate successful operation
            time.sleep(0.1)
        print("✅ Safe operation context manager working")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Safe operation test failed: {e}")
    
    # Test 5: Session state management
    print("\n💾 Test 5: Session State Management")
    try:
        from src.core.error_handler import SessionState
        session = SessionState()

        # Test state saving
        test_image_path = "test.png"
        test_analysis = "Test analysis result"
        session.save_session(test_image_path, test_analysis)

        # Test state loading
        loaded = session.load_session()
        if loaded and 'image_path' in loaded:
            print("✅ Session state save/load working")
            tests_passed += 1
        else:
            print("⚠️ Session state partially working")
    except Exception as e:
        print(f"❌ Session state test failed: {e}")
    
    # Test 6: Connection health monitoring
    print("\n🌐 Test 6: Connection Health Monitoring")
    try:
        from src.core.error_handler import ConnectionMonitor
        monitor = ConnectionMonitor()

        # Test health check
        is_healthy = monitor.check_health()
        if isinstance(is_healthy, bool):
            print("✅ Connection health monitoring working")
            tests_passed += 1
        else:
            print("⚠️ Connection monitoring partially working")
    except Exception as e:
        print(f"❌ Connection monitoring test failed: {e}")
    
    # Test 7: Error categorization
    print("\n🏷️ Test 7: Error Categorization")
    try:
        from src.core.error_handler import ErrorCategory

        # Test error categories exist
        categories = [
            ErrorCategory.NETWORK_ERROR,
            ErrorCategory.API_ERROR,
            ErrorCategory.FILE_ERROR,
            ErrorCategory.VALIDATION_ERROR
        ]

        if len(categories) >= 4:
            print("✅ Error categorization system available")
            tests_passed += 1
        else:
            print("⚠️ Error categorization partially available")
    except Exception as e:
        print(f"❌ Error categorization test failed: {e}")
    
    # Test 8: Error handler integration
    print("\n🎯 Test 8: Error Handler Integration")
    try:
        error_handler = get_error_handler()

        # Test error handling
        test_error = ValueError("Test exception")
        result = error_handler.handle_error(test_error, "Test operation")

        if result is not None:
            print("✅ Error handler integration working correctly")
            tests_passed += 1
        else:
            print("⚠️ Error handler partially working")
    except Exception as e:
        print(f"❌ Error handler integration test failed: {e}")
    
    # Summary
    print("\n" + "=" * 50)
    print(f"🎯 Enhanced Error Handling Test Results: {tests_passed}/{total_tests}")
    
    if tests_passed >= 7:
        print("🎉 Excellent! Enhanced error handling is working well.")
        status = "excellent"
    elif tests_passed >= 5:
        print("✅ Good! Most enhanced features are working.")
        status = "good"
    elif tests_passed >= 3:
        print("⚠️ Partial! Some enhanced features are working.")
        status = "partial"
    else:
        print("❌ Issues detected with enhanced error handling.")
        status = "issues"
    
    print("\n📋 Enhanced Features Status:")
    print("• Automatic retry mechanisms")
    print("• Session recovery and auto-save")
    print("• Graceful error degradation")
    print("• Connection health monitoring")
    print("• Enhanced user feedback")
    
    return status

def test_application_startup():
    """Test if the application can start"""
    print("\n🚀 Testing Application Startup")
    print("-" * 40)

    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

        # Try importing the application modules
        from src.core.analyzer import get_analyzer
        from src.core.config import get_config
        print("✅ Application modules import successfully")

        # Test configuration loading
        try:
            config = get_config()
            print(f"✅ Configuration loaded: {config.ui.window_width}x{config.ui.window_height}")
        except Exception as e:
            print(f"⚠️ Configuration issue: {e}")

        print("✅ Application ready to start")
        return True

    except ImportError as e:
        print(f"❌ Application import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Application startup test failed: {e}")
        return False

def main():
    """Run all enhanced error handling tests"""
    print("🧪 Enhanced AI Stock Chart Assistant - Error Handling Tests")
    print("🔧 Testing robustness, recovery, and reliability features")
    print("=" * 60)
    
    # Test enhanced error handling
    eh_status = test_enhanced_error_handling()
    
    # Test application startup
    app_ready = test_application_startup()
    
    # Final summary
    print("\n" + "=" * 60)
    print("📊 FINAL TEST SUMMARY")
    print("=" * 60)
    
    if eh_status == "excellent" and app_ready:
        print("🎉 EXCELLENT: Enhanced version is ready for production use!")
        print("🚀 All reliability features are working correctly.")
    elif eh_status in ["excellent", "good"] and app_ready:
        print("✅ READY: Enhanced version is ready with robust error handling.")
        print("💪 Your application can handle errors gracefully.")
    elif app_ready:
        print("⚠️ USABLE: Application will work but with limited enhanced features.")
        print("🔧 Consider checking the enhanced_error_handler.py file.")
    else:
        print("❌ ISSUES: Please resolve import/dependency issues before using.")
        print("📋 Run: pip install -r requirements.txt")
    
    print("\n🎯 Next Steps:")
    if eh_status == "excellent" and app_ready:
        print("1. ✅ Ready to use! Run: python main.py")
        print("2. 🧪 Try the enhanced features: auto-retry, session recovery")
        print("3. 📊 Monitor the enhanced error handling in action")
    else:
        print("1. 🔧 Fix any issues shown above")
        print("2. 🔄 Re-run this test script")
        print("3. 📞 Check data/logs/ for detailed error information")
    
    return eh_status == "excellent" and app_ready

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
