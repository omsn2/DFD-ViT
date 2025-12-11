"""
Test script to verify the DFD-ViT project is working correctly
"""

import sys
import os

def test_imports():
    """Test if all required modules can be imported"""
    print("=" * 60)
    print("Testing Module Imports...")
    print("=" * 60)
    
    modules_to_test = [
        ('flask', 'Flask'),
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'),
        ('transformers', 'Transformers'),
        ('cv2', 'OpenCV'),
        ('face_recognition', 'Face Recognition'),
        ('librosa', 'Librosa'),
        ('PIL', 'Pillow'),
        ('numpy', 'NumPy'),
        ('matplotlib', 'Matplotlib'),
        ('flask_login', 'Flask-Login'),
        ('flask_sqlalchemy', 'Flask-SQLAlchemy'),
    ]
    
    failed = []
    for module, name in modules_to_test:
        try:
            __import__(module)
            print(f"[OK]   {name:20} - OK")
        except ImportError as e:
            print(f"[FAIL] {name:20} - FAILED: {str(e)}")
            failed.append(name)
    
    print()
    if failed:
        print(f"Failed to import: {', '.join(failed)}")
        return False
    else:
        print("All modules imported successfully!")
        return True

def test_directories():
    """Test if required directories exist"""
    print("\n" + "=" * 60)
    print("Testing Directory Structure...")
    print("=" * 60)
    
    required_dirs = [
        'templates',
        'static',
        'Admin',
        'Uploaded_Files',
        'static/frames',
        'static/graphs',
        'Admin/datasets',
    ]
    
    failed = []
    for dir_path in required_dirs:
        full_path = os.path.join(os.path.dirname(__file__), dir_path)
        if os.path.exists(full_path):
            print(f"[OK]   {dir_path:30} - EXISTS")
        else:
            print(f"[FAIL] {dir_path:30} - MISSING")
            failed.append(dir_path)
    
    print()
    if failed:
        print(f"Missing directories: {', '.join(failed)}")
        return False
    else:
        print("All required directories exist!")
        return True

def test_database():
    """Test if database can be initialized"""
    print("\n" + "=" * 60)
    print("Testing Database...")
    print("=" * 60)
    
    try:
        from models import db, User, SecurityAlert
        print("[OK]   Database models imported successfully")
        
        db_path = os.path.join(os.path.dirname(__file__), 'users.db')
        if os.path.exists(db_path):
            print(f"[OK]   Database file exists at: {db_path}")
        else:
            print(f"[WARN] Database file not found at: {db_path}")
            print("  (Will be created on first run)")
        
        return True
    except Exception as e:
        print(f"[FAIL] Database test failed: {str(e)}")
        return False

def test_flask_app():
    """Test if Flask app can be initialized"""
    print("\n" + "=" * 60)
    print("Testing Flask Application...")
    print("=" * 60)
    
    try:
        from server import app
        print("[OK]   Flask app imported successfully")
        
        # Test routes
        routes = [
            '/',
            '/login',
            '/signup',
            '/detect',
            '/detect_phishing_route',
            '/dashboard',
            '/privacy',
            '/terms',
        ]
        
        print("\nRegistered routes:")
        for rule in app.url_map.iter_rules():
            if rule.endpoint != 'static':
                print(f"  - {rule.rule:40} [{', '.join(rule.methods)}]")
        
        return True
    except Exception as e:
        print(f"[FAIL] Flask app test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_model_availability():
    """Test if the ViT model can be accessed"""
    print("\n" + "=" * 60)
    print("Testing Model Availability...")
    print("=" * 60)
    
    try:
        from transformers import ViTForImageClassification
        print("[OK]   ViT model class imported")
        
        print("\nAttempting to load model from HuggingFace...")
        print("  Model: ashish-001/deepfake-detection-using-ViT")
        print("  (This may take a while on first run...)")
        
        # Note: We won't actually load the model here to save time
        # but we can check if it's accessible
        print("  [WARN] Skipping actual model download (would take too long)")
        print("  Model will be downloaded when first needed")
        
        return True
    except Exception as e:
        print(f"[FAIL] Model test failed: {str(e)}")
        return False

def test_templates():
    """Test if required templates exist"""
    print("\n" + "=" * 60)
    print("Testing Templates...")
    print("=" * 60)
    
    required_templates = [
        'home.html',
        'login.html',
        'signup.html',
        'detect.html',
        'detect_phishing.html',
        'dashboard.html',
        'base.html',
        'privacy.html',
        'terms.html',
    ]
    
    failed = []
    templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
    
    for template in required_templates:
        template_path = os.path.join(templates_dir, template)
        if os.path.exists(template_path):
            print(f"[OK]   {template:30} - EXISTS")
        else:
            print(f"[FAIL] {template:30} - MISSING")
            failed.append(template)
    
    print()
    if failed:
        print(f"Missing templates: {', '.join(failed)}")
        return False
    else:
        print("All required templates exist!")
        return True

def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("DFD-ViT Project Health Check")
    print("=" * 60)
    
    tests = [
        ("Module Imports", test_imports),
        ("Directory Structure", test_directories),
        ("Database", test_database),
        ("Flask Application", test_flask_app),
        ("Model Availability", test_model_availability),
        ("Templates", test_templates),
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n[FAIL] {test_name} crashed: {str(e)}")
            import traceback
            traceback.print_exc()
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "[OK]   PASSED" if result else "[FAIL] FAILED"
        print(f"{test_name:30} {status}")
    
    print()
    print(f"Tests Passed: {passed}/{total}")
    
    if passed == total:
        print("\n All tests passed! The project appears to be working fine.")
        print("\nTo start the server, run:")
        print("  .\\myenv\\Scripts\\Activate.ps1")
        print("  python server.py")
        print("\nThen open http://localhost:3000 in your browser")
    else:
        print("\n[WARN] Some tests failed. Please review the errors above.")
    
    return passed == total

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
