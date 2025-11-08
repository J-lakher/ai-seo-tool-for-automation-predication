import os, json, sqlite3, datetime as dt
import pandas as pd

DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "app.db")

def ensure_db():
    os.makedirs(DATA_DIR, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        cur = con.cursor()
        cur.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
        cur.execute("CREATE TABLE IF NOT EXISTS projects (name TEXT PRIMARY KEY)")
        cur.execute("""CREATE TABLE IF NOT EXISTS keywords(
            project TEXT, keyword TEXT, volume INT, cpc REAL, difficulty INT, serp_title TEXT)""")
        cur.execute("""CREATE TABLE IF NOT EXISTS ranks(
            project TEXT, day TEXT, keyword TEXT, position INT, url TEXT)""")
        cur.execute("""CREATE TABLE IF NOT EXISTS briefs(
            project TEXT, created TEXT, brief_json TEXT)""")
        cur.execute("""CREATE TABLE IF NOT EXISTS gsc(
            project TEXT, date TEXT, page TEXT, query TEXT, clicks REAL, impressions REAL, ctr REAL, position REAL)""")
        cur.execute("""CREATE TABLE IF NOT EXISTS ga4(
            project TEXT, date TEXT, page TEXT, sessions REAL, users REAL, pageviews REAL)""")
        con.commit()

class DB:
    def __init__(self):
        ensure_db()
        self.active_project = self.get_or_create_default_project()

    # meta helpers
    def _get(self, k, default=None):
        with sqlite3.connect(DB_PATH) as con:
            cur = con.cursor()
            cur.execute("SELECT v FROM meta WHERE k=?", (k,))
            row = cur.fetchone()
        return json.loads(row[0]) if row else default

    def _set(self, k, v):
        with sqlite3.connect(DB_PATH) as con:
            cur = con.cursor()
            cur.execute("REPLACE INTO meta(k,v) VALUES(?,?)", (k, json.dumps(v)))
            con.commit()

    # projects
    def get_or_create_default_project(self):
        with sqlite3.connect(DB_PATH) as con:
            cur = con.cursor()
            cur.execute("INSERT OR IGNORE INTO projects(name) VALUES('default')")
            con.commit()
        self._set("active_project", self._get("active_project","default"))
        return self._get("active_project","default")

    def set_active_project(self, name):
        with sqlite3.connect(DB_PATH) as con:
            cur = con.cursor()
            cur.execute("INSERT OR IGNORE INTO projects(name) VALUES(?)",(name,))
            con.commit()
        self._set("active_project", name)
        self.active_project = name

    def create_project(self, name):
        with sqlite3.connect(DB_PATH) as con:
            cur = con.cursor()
            cur.execute("INSERT OR IGNORE INTO projects(name) VALUES(?)",(name,))
            con.commit()

    def list_projects(self):
        with sqlite3.connect(DB_PATH) as con:
            cur = con.cursor()
            cur.execute("SELECT name FROM projects")
            rows = [r[0] for r in cur.fetchall()]
        return rows

    # keywords
    def save_keywords(self, df: pd.DataFrame):
        df = df.copy()
        df["project"] = self.active_project
        with sqlite3.connect(DB_PATH) as con:
            df.to_sql("keywords", con, if_exists="append", index=False)

    def load_keywords(self) -> pd.DataFrame:
        with sqlite3.connect(DB_PATH) as con:
            df = pd.read_sql_query("SELECT keyword, volume, cpc, difficulty, serp_title FROM keywords WHERE project=?",
                                   con, params=(self.active_project,))
        return df

    # ranks
    def save_ranks(self, rows):
        if not rows: return
        df = pd.DataFrame(rows)
        df["project"] = self.active_project
        with sqlite3.connect(DB_PATH) as con:
            df.to_sql("ranks", con, if_exists="append", index=False)

    def load_ranks(self) -> pd.DataFrame:
        with sqlite3.connect(DB_PATH) as con:
            df = pd.read_sql_query("SELECT day, keyword, position, url FROM ranks WHERE project=? ORDER BY day DESC",
                                   con, params=(self.active_project,))
        return df

    # briefs
    def save_brief(self, brief: dict):
        row = {
            "project": self.active_project,
            "created": dt.datetime.utcnow().isoformat(),
            "brief_json": json.dumps(brief)
        }
        with sqlite3.connect(DB_PATH) as con:
            cur = con.cursor()
            cur.execute("INSERT INTO briefs(project, created, brief_json) VALUES(?,?,?)",
                        (row["project"], row["created"], row["brief_json"]))
            con.commit()

    def load_last_brief(self):
        with sqlite3.connect(DB_PATH) as con:
            cur = con.cursor()
            cur.execute("SELECT brief_json FROM briefs WHERE project=? ORDER BY created DESC LIMIT 1",
                        (self.active_project,))
            row = cur.fetchone()
        return json.loads(row[0]) if row else None

    # GSC
    def save_gsc(self, df):
        df = df.copy(); df["project"] = self.active_project
        with sqlite3.connect(DB_PATH) as con:
            df.to_sql("gsc", con, if_exists="append", index=False)

    def load_gsc(self):
        with sqlite3.connect(DB_PATH) as con:
            df = pd.read_sql_query("SELECT date,page,query,clicks,impressions,ctr,position FROM gsc WHERE project=?",
                                   con, params=(self.active_project,))
        return df

    # GA4
    def save_ga4(self, df):
        df = df.copy(); df["project"] = self.active_project
        with sqlite3.connect(DB_PATH) as con:
            df.to_sql("ga4", con, if_exists="append", index=False)

    def load_ga4(self):
        with sqlite3.connect(DB_PATH) as con:
            df = pd.read_sql_query("SELECT date,page,sessions,users,pageviews FROM ga4 WHERE project=?",
                                   con, params=(self.active_project,))
        return df

    # overview
    def project_overview(self):
        return {
            "project": self.active_project,
            "keywords": len(self.load_keywords()),
            "rank_rows": len(self.load_ranks()),
            "gsc_rows": len(self.load_gsc()),
            "ga4_rows": len(self.load_ga4()),
        }
