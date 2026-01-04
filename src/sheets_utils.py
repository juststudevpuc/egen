import time
import threading 
import gspread 
from oauth2client.service_account import ServiceAccountCredentials
from typing import List
from .config import CREDENTIALS_PATH, SHEET_KEY

def get_sheet(): 
    scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"] 
    creds = ServiceAccountCredentials.from_json_keyfile_name(CREDENTIALS_PATH, scope) 
    client = gspread.authorize(creds) 
    return client.open_by_key(SHEET_KEY).sheet1

class SheetsLogger:
    def __init__(self, sheet, flush_interval_sec: int = 5):
        self.sheet = sheet
        self.buffer = []
        self.last_flush = time.time()
        self.flush_interval_sec = flush_interval_sec
        self.lock = threading.Lock()

    def add(self, row: List[str]):
        with self.lock:
            self.buffer.append(row)

    def flush_async(self):
        with self.lock:
            if not self.buffer:
                self.last_flush = time.time()
                return
            rows = self.buffer
            self.buffer = []
            self.last_flush = time.time()

        def _push(rows_local):
            try:
                # Insert rows near top for freshness
                self.sheet.insert_rows(rows_local, row=2)
                print(f"✅ Flushed {len(rows_local)} logs")
            except Exception as e:
                print(f"❌ Logging error: {e}")

        t = threading.Thread(target=_push, args=(rows,))
        t.daemon = True
        t.start()

    def maybe_flush(self):
        if time.time() - self.last_flush > self.flush_interval_sec:
            self.flush_async()
