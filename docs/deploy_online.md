# Putting the dashboard online (read-only)

The online dashboard shows results that are already computed. It needs no GPU and no model. Data lives in a hosted database, not in this repo.
The "Ask about this district" box is switched off online (it needs the model).

## One-time setup
1. **Hosted database.** Create a free PostgreSQL database with PostGIS (for example Neon: create a project, then run `CREATE EXTENSION postgis;` in its SQL editor).
   Keep the host, user, database name and password.
2. **Load the data** from this laptop: double-click `load_to_online_db.bat` and type the connection details. Read the last lines of `online_load.log`
   (expect "0 failed").
3. **GitHub.** Push this repo (code only: `data/`, runs, hand labels and secrets are in `.gitignore`).
4. **Streamlit Community Cloud** (share.streamlit.io): New app, pick the repo, main file `dashboard/app.py`.
   Under Advanced settings, Secrets, paste:

       EL_DB_HOST = "your-host"
       EL_DB_USER = "your-user"
       EL_DB_NAME = "your-database"
       EL_DB_PASSWORD = "your-password"
       EL_DB_PORT = "5432"
       EL_DB_SSLMODE = "require"
       EL_DISABLE_ASK = "1"

   Never put these values in the repo.
5. Open the link. Click through all seven pages. The first load after a pause is slow (the free tier sleeps).

## Things to know
- Anyone with the link can see it (no login). The data is rainfall, crop figures and public ICAR plans: check that you may show it.
- The database is a copy. After a new run, run `load_to_online_db.bat` again.
