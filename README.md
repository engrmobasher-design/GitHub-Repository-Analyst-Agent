# 🧭 RepoPilot AI: GitHub Repository Analyst Agent

A Streamlit chatbot that analyzes **public** GitHub repositories with one CrewAI
agent (`RepositoryAnalystAgent`) running on Google Gemini.

## Features

- Repository statistics cards and language charts
- README summary (works without AI) and an AI technical explanation
- Follow-up chat with short-term memory
- Agent Activity panel listing real tool and model executions
- Optional MongoDB Atlas long-term memory
- Retry with exponential backoff and model fallback on 429/503

## The three tools

| Tool | GitHub endpoint |
|---|---|
| Repository Info | `GET /repos/{owner}/{repo}` |
| Language Analyzer | `GET /repos/{owner}/{repo}/languages` |
| README Reader | `GET /repos/{owner}/{repo}/readme` |

The agent sees metadata, language statistics and the README. It does **not** read
source files, commits or issue text.

## Deploy using only your web browser

### 1. Get a Gemini API key
Open <https://aistudio.google.com/apikey>, sign in and create a key. Keep it private.
You will paste it into the app's sidebar, not into any file.

### 2. Put the files on GitHub
1. Unzip `RepoPilot_AI.zip` on your computer.
2. Sign in at <https://github.com>, select **+**, then **New repository**.
3. Name it `repopilot-ai` and select **Create repository**.
4. Select the **uploading an existing file** link.
5. Drag in all seven files (the files themselves, not a folder).
6. Select **Commit changes**.

### 3. Deploy on Streamlit Community Cloud
1. Open <https://share.streamlit.io> and sign in with GitHub.
2. Select **Create app**, then choose to deploy from a GitHub repository.
3. Pick your repository, branch `main`, main file path `app.py`.
4. Open **Advanced settings** and choose **Python 3.12**.
5. Optionally paste secrets (see below), then select **Deploy**.
6. The first build can take several minutes.

### 4. Use it
1. Paste your Gemini key in the sidebar and select **Validate key**.
2. Paste a repository URL, such as `https://github.com/pallets/flask`.
3. Select **Analyze Repository**, then open the **Chat** tab.

## Optional secrets

In Streamlit Cloud, add these under **App settings → Secrets**. Never commit them
to GitHub.

```toml
# Long-term memory
MONGODB_URI = "mongodb+srv://USER:PASSWORD@CLUSTER.mongodb.net/?retryWrites=true&w=majority"

# Raises GitHub's hourly request limit. Use a token with no private access.
GITHUB_TOKEN = "your-token"
```

## Optional: MongoDB Atlas memory

1. Sign up at <https://www.mongodb.com/atlas> and create a free cluster.
2. Under **Database Access**, add a user with a long random password and read/write
   access to the `repopilot` database only.
3. Under **Network Access**, allow `0.0.0.0/0`. Streamlit Cloud has no fixed address
   you can list, so your database password is the protection. Make it strong.
4. Select **Connect → Drivers**, copy the connection string and add your password.
   URL-encode special characters in the password.
5. Save it as `MONGODB_URI` in the app secrets.
6. In the app sidebar, enter a **private memory code** of 8 or more characters.
   The same code brings back your history. It is a simple separator, not a login,
   so use a long, unique phrase.

Without MongoDB the app works normally and remembers only the current session.

## Run locally (optional)

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Troubleshooting

| Problem | What to do |
|---|---|
| GitHub rate limit reached | Without a token GitHub allows 60 requests per hour per IP address, and hosted apps share addresses. Wait, or add `GITHUB_TOKEN`. |
| Gemini 429 or 503 | The app retries and switches models. If it still fails, wait or check your quota in AI Studio. |
| No supported model | Google retired or restricted a model. Edit `MODEL_CHAIN` in `agent.py`. |
| Dependency install fails | Confirm Python 3.12 is selected and read the build log. |
| MongoDB cannot connect | Check the password, database user and Network Access. |

## Privacy and security

- The Gemini key lives only in your session and is never written to disk or MongoDB.
- Questions, recent chat and repository text are sent to Google Gemini.
- README content is treated as untrusted, and tools can only read the chosen repository.
- AI answers can be wrong. Check important claims against the repository.

## Project files

`app.py` (UI), `agent.py` (agent and retries), `tools.py` (three tools),
`github_client.py` (REST API), `memory_store.py` (MongoDB), `requirements.txt`,
`README.md`.
