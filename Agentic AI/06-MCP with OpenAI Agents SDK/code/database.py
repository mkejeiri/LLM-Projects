# database.py — Saves and loads data using SQLite (a simple file-based database)
#
# WHAT IS SQLite?
# SQLite is a database that stores everything in a single file (accounts.db).
# Unlike big databases (PostgreSQL, MySQL), it doesn't need a separate server.
# Python has it built-in — no installation needed!
#
# WHAT DOES THIS FILE DO?
# It provides simple functions to:
#   - Save/load account data (as JSON text in the database)
#   - Write audit logs (tracking what happened and when)
#   - Cache stock market prices (so we don't call the API too often)

import sqlite3
# sqlite3 is Python's built-in module for working with SQLite databases.
# You don't need to pip install anything — it comes with Python.

import json
# json converts between Python dictionaries and JSON strings.
# We store account data as JSON strings in the database.

from datetime import datetime
# datetime gives us the current date/time for log timestamps.

from dotenv import load_dotenv
# Loads environment variables from the .env file.

load_dotenv(override=True)

DB = "accounts.db"
# This is the filename for our database. SQLite will create this file
# automatically if it doesn't exist. It's just a regular file on your computer.


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE CREATION — Runs when this file is first imported
# ═══════════════════════════════════════════════════════════════════════════════
#
# A "table" in a database is like a spreadsheet — it has columns and rows.
# We create three tables:
#   1. accounts — stores account data (one row per person)
#   2. logs — stores an audit trail of everything that happens
#   3. market — caches stock prices so we don't spam the API
#
# "CREATE TABLE IF NOT EXISTS" means: create the table only if it doesn't
# already exist. This is safe to run multiple times — it won't delete data.

with sqlite3.connect(DB) as conn:
    # sqlite3.connect(DB) opens (or creates) the database file.
    # "with" ensures the connection is properly closed when we're done.
    # "conn" is our connection to the database.
    
    cursor = conn.cursor()
    # A "cursor" is like a pointer that executes SQL commands.
    # Think of it as a pen that writes instructions for the database.

    # Table 1: accounts
    # Columns: name (text, unique identifier) and account (JSON text blob)
    cursor.execute('CREATE TABLE IF NOT EXISTS accounts (name TEXT PRIMARY KEY, account TEXT)')
    # PRIMARY KEY means each name must be unique — you can't have two "mo" accounts.

    # Table 2: logs
    # Columns: auto-incrementing ID, name, datetime, type, message
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            datetime DATETIME,
            type TEXT,
            message TEXT
        )
    ''')
    # AUTOINCREMENT means each new log gets the next number automatically (1, 2, 3, ...)
    # Triple quotes (''') let you write SQL across multiple lines for readability.

    # Table 3: market
    # Columns: date (unique identifier) and data (JSON of all stock prices)
    cursor.execute('CREATE TABLE IF NOT EXISTS market (date TEXT PRIMARY KEY, data TEXT)')

    conn.commit()
    # commit() saves the changes to the file. Without this, changes are lost!


# ═══════════════════════════════════════════════════════════════════════════════
# ACCOUNT FUNCTIONS — Save and load account data
# ═══════════════════════════════════════════════════════════════════════════════

def write_account(name, account_dict):
    """
    Save an account to the database.
    
    If the account already exists, it gets REPLACED with the new data.
    This is called an "upsert" (update + insert).
    
    Args:
        name: The account holder's name (e.g., "mo")
        account_dict: A Python dictionary with all account data
                      (balance, holdings, transactions, etc.)
    """
    json_data = json.dumps(account_dict)
    # json.dumps() converts a Python dict into a JSON string.
    # {"name": "mo", "balance": 10000} → '{"name": "mo", "balance": 10000}'
    # We store it as text because SQLite doesn't have a "dict" column type.
    
    with sqlite3.connect(DB) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO accounts (name, account)
            VALUES (?, ?)
            ON CONFLICT(name) DO UPDATE SET account=excluded.account
        ''', (name.lower(), json_data))
        # The ? marks are "placeholders" — they get replaced with the values
        # in the tuple (name.lower(), json_data). This prevents SQL injection
        # (a security attack where someone puts malicious SQL in the name).
        #
        # ON CONFLICT(name) DO UPDATE means:
        # "If this name already exists, just update the data instead of crashing."
        
        conn.commit()  # Save to disk!


def read_account(name):
    """
    Load an account from the database.
    
    Args:
        name: The account holder's name (e.g., "mo")
    
    Returns:
        A Python dictionary with account data, OR None if the account doesn't exist.
    """
    with sqlite3.connect(DB) as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT account FROM accounts WHERE name = ?', (name.lower(),))
        # SELECT = "give me data from the database"
        # WHERE name = ? = "only the row where name matches"
        
        row = cursor.fetchone()
        # fetchone() gets the first matching row (or None if no match)
        
        return json.loads(row[0]) if row else None
        # json.loads() converts JSON string back to a Python dict.
        # row[0] = the first column (account text).
        # "if row else None" = return None if no account was found.


# ═══════════════════════════════════════════════════════════════════════════════
# LOG FUNCTIONS — Audit trail of everything that happens
# ═══════════════════════════════════════════════════════════════════════════════

def write_log(name: str, type: str, message: str):
    """
    Record something that happened (like a diary entry for the account).
    
    Every buy, sell, strategy change, etc. gets logged here.
    Useful for debugging: "why did the AI buy 100 shares of TSLA at 3am?"
    
    Args:
        name: Which account this log is about
        type: Category (e.g., "account", "market")
        message: What happened (e.g., "Bought 3 of AMZN")
    """
    with sqlite3.connect(DB) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO logs (name, datetime, type, message)
            VALUES (?, datetime('now'), ?, ?)
        ''', (name.lower(), type, message))
        # datetime('now') is a SQLite function that inserts the current time.
        # We don't need Python's datetime here — SQLite handles it for us.
        conn.commit()


def read_log(name: str, last_n=10):
    """
    Read the most recent log entries for an account.
    
    Args:
        name: Which account to get logs for
        last_n: How many entries to return (default: last 10)
    
    Returns:
        A list of tuples: [(datetime, type, message), ...]
        Ordered from oldest to newest.
    """
    with sqlite3.connect(DB) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            SELECT datetime, type, message FROM logs 
            WHERE name = ? 
            ORDER BY datetime DESC
            LIMIT ?
        ''', (name.lower(), last_n))
        # ORDER BY datetime DESC = newest first
        # LIMIT ? = only return this many rows
        
        return reversed(cursor.fetchall())
        # reversed() flips the order so we get oldest→newest
        # (We queried DESC to get the LAST N entries, but we want them in order)


# ═══════════════════════════════════════════════════════════════════════════════
# MARKET DATA FUNCTIONS — Cache stock prices to avoid API spam
# ═══════════════════════════════════════════════════════════════════════════════

def write_market(date: str, data: dict) -> None:
    """
    Save today's stock prices to the database.
    
    This acts as a cache: we fetch prices from the API once per day,
    then save them. Future requests just read from the database (fast!)
    instead of calling the API again (slow, and might have rate limits).
    
    Args:
        date: Today's date as a string (e.g., "2025-06-08")
        data: Dict of all stock prices {symbol: price}
              e.g., {"AMZN": 185.50, "AAPL": 195.20, "TSLA": 178.30, ...}
    """
    data_json = json.dumps(data)
    with sqlite3.connect(DB) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO market (date, data)
            VALUES (?, ?)
            ON CONFLICT(date) DO UPDATE SET data=excluded.data
        ''', (date, data_json))
        conn.commit()


def read_market(date: str) -> dict | None:
    """
    Load cached stock prices for a given date.
    
    Args:
        date: The date to look up (e.g., "2025-06-08")
    
    Returns:
        Dict of {symbol: price}, or None if no data is cached for that date.
        
    The "dict | None" type hint means: "this returns either a dict OR None"
    (The | symbol means "or" in type hints — requires Python 3.10+)
    """
    with sqlite3.connect(DB) as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT data FROM market WHERE date = ?', (date,))
        row = cursor.fetchone()
        return json.loads(row[0]) if row else None
