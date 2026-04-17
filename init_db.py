import sqlite3

conn = sqlite3.connect("agriculture.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nitrogen REAL,
    phosphorus REAL,
    potassium REAL,
    temperature REAL,
    humidity REAL,
    ph REAL,
    rainfall REAL,
    result TEXT
)
""")

conn.commit()
conn.close()

print("Database created successfully!")