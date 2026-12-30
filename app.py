"""RepoPilot AI: Streamlit dashboard."""

from __future__ import annotations

import html
import os

import altair as alt
import pandas as pd
import streamlit as st

import tools
from agent import (AgentError, analysis_prompt, question_prompt, run_with_fallback,
                   validate_api_key)
from github_client import GitHubClient, GitHubError, parse_repo_url
from memory_store import (MIN_CODE_LENGTH, MemoryError_, MemoryStore, profile_id)

STYLES = ["Balanced", "Concise", "Detailed", "Beginner-friendly"]

CSS = """
<style>
.rp-header {background:#0d1117; border:1px solid #30363d; border-radius:10px;
  padding:18px 22px; margin-bottom:16px;}
.rp-header h1 {color:#f0f6fc; font-size:1.6rem; margin:0; padding:0;}
.rp-header p {color:#8b949e; margin:4px 0 0;}
.rp-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr));
  gap:10px; margin:10px 0 18px;}
.rp-card {border:1px solid rgba(128,128,128,.35); border-radius:8px; padding:12px 14px;}
.rp-card small {opacity:.7; display:block;}
.rp-card b {font-size:1.35rem; overflow-wrap:anywhere;}
div.stButton > button[kind="primary"] {background:#238636; border-color:#238636;
  color:#fff;}
</style>
"""


def secret(name: str) -> str:
    """Read a setting from Streamlit secrets or the environment."""
    try:
        value = st.secrets.get(name, "")
    except Exception:  # No secrets file is a normal situation.
        value = ""
    return str(value or os.environ.get(name, ""))


@st.cache_resource(show_spinner=False)
def get_store(uri: str) -> MemoryStore:
    return MemoryStore(uri)


def init_state() -> None:
    defaults = {
        "repo": None,          # Data for the analyzed repository.
        "messages": [],        # Short-term chat memory.
        "activity": [],        # Real tool and model executions.
        "models": [],          # Filled only after the key is validated.
        "validated_key": "",
        "style": STYLES[0],
        "loaded_profile": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if "github" not in st.session_state:
        st.session_state.github = GitHubClient(secret("GITHUB_TOKEN") or None)


def new_chat() -> None:
    st.session_state.messages = []


def clear_analysis() -> None:
    st.session_state.repo = None
    st.session_state.messages = []
    st.session_state.activity = []
    st.session_state.repo_url = ""


def context_for(repo: dict) -> tools.RepoContext:
    return tools.RepoContext(st.session_state.github, repo["owner"], repo["name"],
                             st.session_state.activity)


def gemini_ready(api_key: str) -> bool:
    return bool(api_key) and api_key == st.session_state.validated_key


def sidebar() -> tuple[str, MemoryStore | None, str | None]:
    store, profile = None, None
    with st.sidebar:
        st.header("Settings")
        api_key = st.text_input(
            "Gemini API key", type="password",
            help="Create one in Google AI Studio. It stays in this session only.",
        ).strip()
        if st.button("Validate key", width="stretch"):
            st.session_state.validated_key = ""
            try:
                st.session_state.models = validate_api_key(api_key)
                st.session_state.validated_key = api_key
            except AgentError as exc:
                st.error(str(exc))
        if gemini_ready(api_key):
            st.success(f"Key accepted · {st.session_state.models[0]}")
        else:
            st.caption("Validate a key to enable AI explanations and chat.")

        st.subheader("Long-term memory (optional)")
        uri = secret("MONGODB_URI")
        if not uri:
            st.caption("Off. Add MONGODB_URI to app secrets to enable it.")
        else:
            code = st.text_input(
                "Private memory code", type="password",
                help="Use a long, unique phrase. Anyone who knows it can see "
                     "this history. Do not reuse a password.",
            )
            profile = profile_id(code)
            if not profile:
                st.caption(f"Enter at least {MIN_CODE_LENGTH} characters.")
            else:
                try:
                    store = get_store(uri)
                    if st.session_state.loaded_profile != profile:
                        saved = store.load_preferences(profile).get("style")
                        if saved in STYLES:
                            st.session_state.style = saved
                        st.session_state.loaded_profile = profile
                except MemoryError_ as exc:
                    st.warning(str(exc))
                    store = None

        st.selectbox("Answer style", STYLES, key="style")

        if store and profile:
            try:
                if st.button("Save preference", width="stretch"):
                    store.save_preferences(profile, st.session_state.style)
                    st.success("Saved.")
                history = store.recent_repositories(profile)
                if history:
                    st.caption("Previously analyzed")
                    for item in history:
                        st.markdown(f"- [{item['full_name']}]({item['url']})")
                if st.button("Delete my saved data", width="stretch"):
                    store.forget(profile)
                    st.session_state.loaded_profile = ""
                    st.success("Deleted.")
            except MemoryError_ as exc:
                st.warning(str(exc))

        st.divider()
        st.button("New Chat", on_click=new_chat, width="stretch")
        st.button("Clear Analysis", on_click=clear_analysis, width="stretch")
    return api_key, store, profile


def analyze(url: str, api_key: str, store: MemoryStore | None,
            profile: str | None) -> None:
    try:
        owner, name = parse_repo_url(url)
    except GitHubError as exc:
        st.error(str(exc))
        return

    ctx = tools.RepoContext(st.session_state.github, owner, name,
                            st.session_state.activity)
    repo = {"owner": owner, "name": name, "languages": [], "readme": None,
            "explanation": "", "model": "", "warnings": []}
    with st.spinner("Reading the repository from GitHub…"):
        try:
            repo["info"] = tools.execute(ctx, tools.REPO_INFO, "Dashboard")
        except GitHubError as exc:
            st.error(str(exc))
            return
        for key, tool_name in (("languages", tools.LANGUAGES), ("readme", tools.README)):
            try:
                repo[key] = tools.execute(ctx, tool_name, "Dashboard")
            except GitHubError as exc:
                repo["warnings"].append(f"{tool_name}: {exc}")

    st.session_state.repo = repo
    st.session_state.messages = []
    if gemini_ready(api_key):
        explain(api_key)
    save_to_memory(store, profile)


def explain(api_key: str) -> None:
    repo = st.session_state.repo
    with st.spinner("RepositoryAnalystAgent is analyzing…"):
        try:
            answer, model = run_with_fallback(
                api_key, st.session_state.models, context_for(repo),
                analysis_prompt(repo["info"]["full_name"], st.session_state.style),
            )
            repo["explanation"], repo["model"] = answer, model
        except AgentError as exc:
            st.error(str(exc))


def save_to_memory(store: MemoryStore | None, profile: str | None) -> None:
    repo = st.session_state.repo
    if not (store and profile and repo):
        return
    summary = repo["explanation"] or (
        tools.summarize_readme(repo["readme"]) if repo["readme"] else ""
    )
    try:
        store.save_repository(profile, repo["info"], summary)
    except MemoryError_ as exc:
        st.warning(str(exc))


def show_stats(info: dict) -> None:
    st.subheader(info["full_name"])
    st.text(info["description"])
    st.markdown(f"[Open on GitHub]({info['url']})")
    if info["archived"]:
        st.warning("This repository is archived (read-only).")
    cards = [
        ("⭐ Stars", f"{info['stars']:,}"),
        ("🍴 Forks", f"{info['forks']:,}"),
        ("🐞 Open issues + PRs", f"{info['open_issues']:,}"),
        ("👤 Owner", info["owner"]),
        ("📄 License", info["license"]),
        ("🕒 Last push", info["updated_at"] or "Unknown"),
    ]
    body = "".join(
        f'<div class="rp-card"><small>{html.escape(label)}</small>'
        f"<b>{html.escape(str(value))}</b></div>"
        for label, value in cards
    )
    st.markdown(f'<div class="rp-grid">{body}</div>', unsafe_allow_html=True)


def show_languages(languages: list[dict]) -> None:
    if not languages:
        st.info("No language data is available for this repository.")
        return
    data = pd.DataFrame(languages)
    top = data.head(8).copy()
    if len(data) > 8:
        rest = data.iloc[8:]
        top.loc[len(top)] = ["Other", rest["bytes"].sum(), round(rest["percent"].sum(), 2)]
    tooltip = ["language:N", "percent:Q", "bytes:Q"]
    donut = alt.Chart(top).mark_arc(innerRadius=60).encode(
        theta="bytes:Q", color=alt.Color("language:N", title="Language"),
        tooltip=tooltip,
    )
    bars = alt.Chart(top).mark_bar().encode(
        x=alt.X("percent:Q", title="Share (%)"),
        y=alt.Y("language:N", sort="-x", title=None),
        tooltip=tooltip,
    )
    left, right = st.columns(2)
    left.altair_chart(donut, width="stretch")
    right.altair_chart(bars, width="stretch")
    st.dataframe(data, hide_index=True, width="stretch")


def show_documentation(api_key: str) -> None:
    repo = st.session_state.repo
    st.markdown("#### README summary (extracted from the file)")
    if repo["readme"]:
        with st.container(border=True):
            st.markdown(tools.summarize_readme(repo["readme"]))
    else:
        st.info("No readable README was found.")

    st.markdown("#### AI summary and technical explanation")
    if repo["explanation"]:
        st.caption(f"Generated by {repo['model']}. Verify important details.")
        st.markdown(repo["explanation"])
    elif gemini_ready(api_key):
        if st.button("Generate explanation"):
            explain(api_key)
            if repo["explanation"]:
                st.rerun()
    else:
        st.info("Validate a Gemini API key in the sidebar to generate this.")


def show_chat(api_key: str) -> None:
    conversation = st.container()  # Keeps new messages above the input box.
    with conversation:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    ready = gemini_ready(api_key)
    question = st.chat_input(
        "Ask a technical question about this repository" if ready
        else "Validate a Gemini API key to chat",
        disabled=not ready,
    )
    if not question:
        return
    repo = st.session_state.repo
    history = list(st.session_state.messages)
    with conversation:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Checking the repository…"):
                try:
                    answer, _ = run_with_fallback(
                        api_key, st.session_state.models, context_for(repo),
                        question_prompt(repo["info"]["full_name"], question, history,
                                        st.session_state.style),
                    )
                except AgentError as exc:
                    st.error(str(exc))
                    return
            st.markdown(answer)
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


def show_activity(panel) -> None:
    with panel.container(border=True):
        st.markdown("#### Agent Activity")
        if not st.session_state.activity:
            st.caption("Tool executions will appear here.")
        for event in reversed(st.session_state.activity[-25:]):
            icon = "✅" if event["status"] == "success" else "❌"
            st.markdown(f"{icon} **{event['name']}**")
            st.caption(f"{event['time']} · {event['source']} · {event['seconds']}s")
            st.text(event["detail"])
        remaining = st.session_state.github.rate_remaining
        if remaining is not None:
            st.caption(f"GitHub requests left this hour: {remaining}")


def main() -> None:
    st.set_page_config(page_title="RepoPilot AI", page_icon="🧭", layout="wide")
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="rp-header"><h1>🧭 RepoPilot AI</h1>'
        "<p>GitHub Repository Analyst Agent</p></div>",
        unsafe_allow_html=True,
    )
    api_key, store, profile = sidebar()

    main_col, activity_col = st.columns([3, 1], gap="large")
    panel = activity_col.empty()
    with main_col:
        with st.form("repo_form"):
            url = st.text_input("GitHub repository URL", key="repo_url",
                                placeholder="https://github.com/streamlit/streamlit")
            submitted = st.form_submit_button("Analyze Repository", type="primary")
        if submitted:
            analyze(url, api_key, store, profile)

        repo = st.session_state.repo
        if repo:
            show_stats(repo["info"])
            for warning in repo["warnings"]:
                st.warning(warning)
            overview, languages, chat = st.tabs(["📘 Documentation", "📊 Languages",
                                                 "💬 Chat"])
            with overview:
                show_documentation(api_key)
            with languages:
                show_languages(repo["languages"])
            with chat:
                show_chat(api_key)
        else:
            st.info("Paste a public repository URL and select Analyze Repository.")
    show_activity(panel)  # Drawn last so it includes this run's events.


if __name__ == "__main__":
    main()
