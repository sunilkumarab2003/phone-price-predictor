#!/bin/bash
# ── PhonePrice AI — Quick Setup ──────────────────────────────────────────────
echo "================================================"
echo "  PhonePrice AI — Django + ML Setup"
echo "================================================"

# 1. Install dependencies
echo ""
echo "[1/4] Installing Python packages..."
pip install -r requirements.txt -q

# 2. Run migrations
echo "[2/4] Setting up database..."
python manage.py migrate --run-syncdb

# 3. Create a default superuser (optional, skip if exists)
echo "[3/4] Creating demo user (username: demo, password: demo123)..."
python manage.py shell -c "
from django.contrib.auth.models import User
if not User.objects.filter(username='demo').exists():
    User.objects.create_user('demo', 'demo@example.com', 'demo123', first_name='Demo', last_name='User')
    print('  Demo user created.')
else:
    print('  Demo user already exists.')
"

# 4. Run server
echo "[4/4] Starting development server at http://127.0.0.1:8000"
echo ""
echo "  Login: username=demo  password=demo123"
echo "================================================"
python manage.py runserver
