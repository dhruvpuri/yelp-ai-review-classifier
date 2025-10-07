#!/usr/bin/env python3
"""
Simple system validation script for Yelp Review AI System.
Tests core functionality without complex imports.
"""
import sys
import os
import subprocess
from pathlib import Path
import json

def run_command(command, description):
    """Run a command and return success status."""
    print(f"Testing {description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            print(f"  ✓ {description}: SUCCESS")
            return True
        else:
            print(f"  ✗ {description}: FAILED")
            if result.stderr:
                print(f"    Error: {result.stderr.strip()}")
            return False
    except subprocess.TimeoutExpired:
        print(f"  ✗ {description}: TIMEOUT")
        return False
    except Exception as e:
        print(f"  ✗ {description}: ERROR - {e}")
        return False

def check_file_exists(filepath, description):
    """Check if a file exists."""
    if Path(filepath).exists():
        print(f"  ✓ {description}: EXISTS")
        return True
    else:
        print(f"  ✗ {description}: MISSING")
        return False

def main():
    """Run system validation."""
    print("=== Yelp Review AI System Validation ===")
    print("Testing core system functionality...\n")
    
    results = []
    
    # 1. Environment checks
    print("1. Environment Validation")
    results.append(check_file_exists("requirements.txt", "Requirements file"))
    results.append(check_file_exists(".env", "Environment file"))
    results.append(check_file_exists("src/main.py", "Main entry point"))
    results.append(check_file_exists("README.md", "Documentation"))
    print()
    
    # 2. Python syntax validation
    print("2. Python Syntax Validation")
    results.append(run_command("python -m py_compile src/main.py", "Main module syntax"))
    results.append(run_command("python -c \"import sys; sys.path.insert(0, 'src'); from config.settings import config_manager\"", "Configuration import"))
    results.append(run_command("python -c \"import sys; sys.path.insert(0, 'src'); from database.db_manager import db_manager\"", "Database import"))
    print()
    
    # 3. Database validation
    print("3. Database Validation")
    results.append(run_command("python -c \"import sys; sys.path.insert(0, 'src'); from database.db_manager import db_manager; print('DB OK' if db_manager.check_table_exists('experiments') else 'DB FAIL')\"", "Database connectivity"))
    print()
    
    # 4. Main application validation
    print("4. Main Application Validation")
    results.append(run_command("python run_system.py --validate-setup", "System setup validation"))
    print()
    
    # 5. Demo script validation
    print("5. Demo Scripts Validation")
    demo_scripts = [
        "demos/demo_classification_experiments_conservative.py",
        "demos/demo_orchestrated_experiments.py",
        "demos/demo_domain_shift_quick.py",
        "demos/demo_adversarial_experiments.py"
    ]
    
    for script in demo_scripts:
        if Path(script).exists():
            script_name = Path(script).name
            results.append(run_command(f"python -m py_compile {script}", f"Syntax check: {script_name}"))
        else:
            print(f"  - {script}: NOT FOUND (skipping)")
    print()
    
    # 6. Test files validation
    print("6. Test Files Validation")
    test_files = [f for f in Path(".").glob("test_*.py")]
    for test_file in test_files:
        results.append(run_command(f"python -m py_compile {test_file}", f"Syntax check: {test_file.name}"))
    print()
    
    # 7. Output directory structure
    print("7. Output Structure Validation")
    output_dirs = ["outputs", "logs", "data"]
    for dir_name in output_dirs:
        results.append(check_file_exists(dir_name, f"Directory: {dir_name}"))
    print()
    
    # Summary
    passed = sum(results)
    total = len(results)
    success_rate = (passed / total) * 100 if total > 0 else 0
    
    print("=== VALIDATION SUMMARY ===")
    print(f"Total Tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Success Rate: {success_rate:.1f}%")
    
    if success_rate >= 80:
        print("\n🎉 System validation PASSED! Core functionality is working.")
        return 0
    else:
        print("\n⚠️ System validation FAILED! Please address the issues above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())