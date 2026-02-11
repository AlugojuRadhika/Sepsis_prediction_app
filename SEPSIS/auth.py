import json
import os
import hashlib
import secrets
from datetime import datetime, timedelta
from functools import wraps
from flask import session, redirect, url_for, flash

# File paths
USERS_FILE = 'users.json'
SESSIONS_FILE = 'sessions.json'

def hash_password(password):
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

def generate_session_token():
    """Generate a random session token"""
    return secrets.token_urlsafe(32)

def load_users():
    """Load users from JSON file"""
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_users(users):
    """Save users to JSON file"""
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

def load_sessions():
    """Load active sessions from JSON file"""
    if os.path.exists(SESSIONS_FILE):
        with open(SESSIONS_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_sessions(sessions):
    """Save sessions to JSON file"""
    with open(SESSIONS_FILE, 'w') as f:
        json.dump(sessions, f, indent=2)

def register_user(username, email, password, full_name):
    """Register a new user"""
    users = load_users()
    
    # Check if username or email already exists
    for user in users.values():
        if user['username'] == username:
            return False, "Username already exists"
        if user['email'] == email:
            return False, "Email already exists"
    
    # Create new user
    user_id = str(len(users) + 1)
    users[user_id] = {
        'id': user_id,
        'username': username,
        'email': email,
        'password': hash_password(password),
        'full_name': full_name,
        'created_at': datetime.now().isoformat(),
        'last_login': None
    }
    
    save_users(users)
    return True, "Registration successful"

def login_user(username, password):
    """Login a user"""
    users = load_users()
    
    # Find user by username
    user = None
    for u in users.values():
        if u['username'] == username:
            user = u
            break
    
    if not user:
        return False, "Invalid username or password"
    
    # Check password
    if user['password'] != hash_password(password):
        return False, "Invalid username or password"
    
    # Create session
    sessions = load_sessions()
    session_token = generate_session_token()
    sessions[session_token] = {
        'user_id': user['id'],
        'username': user['username'],
        'created_at': datetime.now().isoformat(),
        'expires_at': (datetime.now() + timedelta(hours=24)).isoformat()
    }
    
    # Update last login
    user['last_login'] = datetime.now().isoformat()
    save_users(users)
    save_sessions(sessions)
    
    return True, session_token

def logout_user(session_token):
    """Logout a user"""
    sessions = load_sessions()
    if session_token in sessions:
        del sessions[session_token]
        save_sessions(sessions)
    return True

def get_user_by_session(session_token):
    """Get user information from session token"""
    sessions = load_sessions()
    if session_token not in sessions:
        return None
    
    session_data = sessions[session_token]
    expires_at = datetime.fromisoformat(session_data['expires_at'])
    
    # Check if session has expired
    if datetime.now() > expires_at:
        del sessions[session_token]
        save_sessions(sessions)
        return None
    
    # Get user data
    users = load_users()
    user_id = session_data['user_id']
    
    if user_id in users:
        user = users[user_id].copy()
        user.pop('password', None)  # Don't return password
        return user
    
    return None

def require_login(f):
    """Decorator to require login for routes"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        session_token = session.get('session_token')
        if not session_token:
            return redirect(url_for('login'))
        
        user = get_user_by_session(session_token)
        if not user:
            session.pop('session_token', None)
            return redirect(url_for('login'))
        
        return f(*args, **kwargs)
    return decorated_function

def cleanup_expired_sessions():
    """Clean up expired sessions"""
    sessions = load_sessions()
    current_time = datetime.now()
    expired_sessions = []
    
    for token, session_data in sessions.items():
        expires_at = datetime.fromisoformat(session_data['expires_at'])
        if current_time > expires_at:
            expired_sessions.append(token)
    
    for token in expired_sessions:
        del sessions[token]
    
    if expired_sessions:
        save_sessions(sessions)

def get_user_stats():
    """Get user statistics"""
    users = load_users()
    sessions = load_sessions()
    
    total_users = len(users)
    active_sessions = len(sessions)
    
    # Count users created in last 30 days
    thirty_days_ago = datetime.now() - timedelta(days=30)
    recent_users = 0
    for user in users.values():
        created_at = datetime.fromisoformat(user['created_at'])
        if created_at > thirty_days_ago:
            recent_users += 1
    
    return {
        'total_users': total_users,
        'active_sessions': active_sessions,
        'recent_users': recent_users
    } 