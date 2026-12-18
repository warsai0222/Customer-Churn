# Hosting it online

After this, nothing runs on your computer. The pieces:

| Piece | Where | What it does |
|---|---|---|
| Dashboard | Streamlit Community Cloud | The app people open |
| Database | Neon (PostgreSQL) | Bronze, silver and gold tables |
| MLflow | DagsHub | Runs, metrics and the model registry |
| Monthly monitor | GitHub Actions | Drift check and retraining on the 3rd of each month |

Free-tier limits change. Check each service's current plan before relying on it.

## Steps (about 30 minutes)

1. **Neon.** Sign up at neon.tech, create a project, and copy the *connection string* (it looks like `postgresql://user:password@host/dbname?sslmode=require`).
2. **DagsHub.** Sign up at dagshub.com and create a repository (you can connect this GitHub repo). Open it, choose *Remote > Experiments*, and copy the **MLflow tracking URI** (ends in `.mlflow`). Under *Settings > Tokens* create an access token.
3. **GitHub secrets.** In the repository: *Settings > Secrets and variables > Actions > New repository secret*. Add:
   `DATABASE_URL`, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` (your DagsHub username), `MLFLOW_TRACKING_PASSWORD` (the token).
4. **First load.** *Actions > hosted-load > Run workflow.* It creates the schemas, loads the data, trains the first model and scores every customer. Takes a few minutes.
5. **Dashboard.** At share.streamlit.io sign in with GitHub, *New app*, pick this repository, branch `main`, main file `app/Home.py`. Under *Advanced settings* choose Python 3.13 and paste the contents of `.streamlit/secrets.toml.example` into *Secrets* with your real values, including `UPLOAD_PASSWORD`.
6. **Free your computer.** Once the app loads: `make mlflow-stop`, `make clean-db` (deletes the local database), then delete the `mlartifacts` and `.venv` folders. `make setup` brings them back.

## Good to know

- **Never paste the secrets into a file in the repository.** The repo is public. They go only into GitHub secrets and the Streamlit secrets box.
- **Password.** The Monthly update page is locked online. It stays locked unless `UPLOAD_PASSWORD` is set.
- **Sleep.** Free apps and databases may sleep when idle, so the first visit after a quiet spell can be slow.
- **Model registry.** The app loads the champion model by its alias. Confirm DagsHub's MLflow supports aliases when you run step 4. If the workflow fails at registering or loading the model, tell me and I will adapt it.
- **Monitor schedule.** GitHub pauses scheduled runs after 60 days without repository activity.
