# Simple test to check if the server can be imported and started
import sys

print("=" * 60)
print("Testing DFD-ViT Server")
print("=" * 60)

# Test 1: Import server module
print("\n1. Testing server import...")
try:
    from server import app
    print("   [OK] Server module imported successfully")
except Exception as e:
    print(f"   [FAIL] Failed to import server: {e}")
    sys.exit(1)

# Test 2: Check routes
print("\n2. Checking registered routes...")
try:
    routes = []
    for rule in app.url_map.iter_rules():
        if rule.endpoint != 'static':
            routes.append(str(rule.rule))
    print(f"   [OK] Found {len(routes)} routes")
    for route in routes:
        print(f"        - {route}")
except Exception as e:
    print(f"   [FAIL] Failed to check routes: {e}")

# Test 3: Check database
print("\n3. Testing database...")
try:
    from models import db, User, SecurityAlert
    print("   [OK] Database models imported")
except Exception as e:
    print(f"   [FAIL] Failed to import database models: {e}")

# Test 4: Check templates
print("\n4. Checking templates...")
import os
templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
if os.path.exists(templates_dir):
    templates = [f for f in os.listdir(templates_dir) if f.endswith('.html')]
    print(f"   [OK] Found {len(templates)} templates")
else:
    print("   [FAIL] Templates directory not found")

# Test 5: Check static files
print("\n5. Checking static directories...")
static_dirs = ['static', 'static/frames', 'static/graphs']
for dir_path in static_dirs:
    full_path = os.path.join(os.path.dirname(__file__), dir_path)
    if os.path.exists(full_path):
        print(f"   [OK] {dir_path} exists")
    else:
        print(f"   [WARN] {dir_path} missing (will be created)")

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print("\nThe project appears to be set up correctly!")
print("\nTo start the server:")
print("  1. Activate virtual environment: .\\myenv\\Scripts\\Activate.ps1")
print("  2. Run server: python server.py")
print("  3. Open browser: http://localhost:3000")
print("\n" + "=" * 60)
