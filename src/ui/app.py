"""Streamlit dashboard: system state, batch scoring, drift report and demo controls.

Run with ``streamlit run src/ui/app.py``.
"""

from threading import Lock
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from mlflow.exceptions import MlflowException

from src.config import Settings, get_settings
from src.data.preprocess import TARGET_COLUMN
from src.models.rollback import RollbackError, request_rollback
from src.monitoring.simulator import Mode, SimulationError, simulate
from src.ui import client

COLORS = {
    "light": {"model": "#257de0", "muted": "#b4b4b4", "bad": "#dc3c3d", "line": "#666666"},
    "dark": {"model": "#338ced", "muted": "#6e6e6e", "bad": "#dc3c3d", "line": "#9c9c9c"},
}
BAR_STYLE: dict[str, Any] = {"cornerradius": 4}
REPORT_HEIGHT = 900
HISTOGRAM_BINS = 20


def get_colors() -> dict[str, str]:
    """Return the chart colors for the theme of the viewer."""
    return COLORS["dark" if st.context.theme.type == "dark" else "light"]


@st.cache_resource
def get_simulation_lock() -> Lock:
    """Return the lock that keeps two browser tabs from overwriting each other's labels."""
    return Lock()


@st.cache_data(ttl=5, show_spinner=False)
def load_versions(_settings: Settings) -> pd.DataFrame:
    """Return the model versions, cached because each one takes a request."""
    return client.list_versions(_settings)


def draw_versions(versions: pd.DataFrame) -> go.Figure:
    """Draw the F1 of each version next to the champion it was compared with."""
    colors = get_colors()
    names = [
        f"v{row.version}<br>{row.status}" if row.status else f"v{row.version}"
        for row in versions.itertuples()
    ]
    rolled_back = versions["status"] == "Rolled back"
    figure = go.Figure()
    for label, values, color, group in (
        ("This version", versions["f1"].where(~rolled_back), colors["model"], "version"),
        ("This version, rolled back", versions["f1"].where(rolled_back), colors["bad"], "version"),
        ("Champion at the time", versions["compared_f1"], colors["muted"], "compared"),
    ):
        if values.notna().any():
            figure.add_bar(
                x=names,
                y=values,
                name=label,
                offsetgroup=group,
                marker={"color": color, **BAR_STYLE},
                hovertemplate=f"{label}: %{{y:.3f}}<extra></extra>",
            )
    figure.update_layout(
        barmode="group",
        bargap=0.45,
        bargroupgap=0.08,
        height=360,
        margin={"t": 10, "b": 10, "l": 10, "r": 10},
        legend={"orientation": "h", "y": 1.12},
        yaxis={"range": [0, 1.02], "title": "F1"},
        showlegend=True,
    )
    return figure


def draw_probabilities(probabilities: pd.Series, threshold: float) -> go.Figure:
    """Draw how many transactions got which fraud probability."""
    colors = get_colors()
    figure = go.Figure(
        go.Histogram(
            x=probabilities,
            xbins={"start": 0, "end": 1, "size": 1 / HISTOGRAM_BINS},
            marker={"color": colors["model"], **BAR_STYLE},
            hovertemplate="Probability %{x}<br>%{y} transactions<extra></extra>",
        )
    )
    figure.add_vline(
        x=threshold,
        line={"color": colors["line"], "width": 1.5, "dash": "6px,4px"},
        annotation_text=f"Fraud above {threshold:g}",
    )
    figure.update_layout(
        bargap=0.08,
        height=320,
        margin={"t": 25, "b": 10, "l": 10, "r": 10},
        xaxis={"range": [0, 1], "title": "Fraud probability"},
        yaxis={"type": "log", "title": "Transactions (log scale)", "dtick": 1},
        showlegend=False,
    )
    return figure


def show_overview(settings: Settings) -> None:
    """Show what is being served and how the model versions compare."""
    served: str | None = None
    api_status = "Down"
    try:
        health = client.get_health(settings)
        served = health["model_version"]
        api_status = "Healthy" if health["status"] == "ok" else "No model"
    except client.ServiceError as error:
        st.error(str(error))

    versions: pd.DataFrame | None = None
    try:
        versions = load_versions(settings)
    except client.ServiceError as error:
        st.error(str(error))

    def find(status: str) -> str | None:
        if versions is None:
            return None
        found = versions.loc[versions["status"] == status, "version"]
        return None if found.empty else str(found.iloc[-1])

    champion, previous = find("Champion"), find("Previous champion")
    columns = st.columns(4)
    for column, label, value in zip(
        columns,
        ("API", "Serving", "Champion", "Previous champion"),
        (api_status, served, champion, previous),
        strict=True,
    ):
        shown = value if label == "API" else f"v{value}" if value else "None"
        column.metric(label, shown, border=True)
    if served and champion and served != champion:
        st.warning(
            f"The API serves v{served}, but the champion is v{champion}. "
            "The healer reloads the API at its next check."
        )

    if versions is not None:
        st.subheader("Model versions")
        st.plotly_chart(draw_versions(versions), key="versions")
        st.caption(
            "Compare only the two bars of one version: they were scored on the same "
            "transactions, while other versions were scored on different ones. A model that was "
            "rolled back can have the highest score, if it was judged by wrong labels."
        )
        with st.expander("Show as table"):
            st.dataframe(versions.iloc[::-1], hide_index=True)


def show_results(result: client.BatchResult, source: str, settings: Settings) -> None:
    """Show the predictions of a scored batch."""
    rows = result.rows
    flagged = rows[rows["is_fraud"]].sort_values("fraud_probability", ascending=False)
    columns = st.columns(3)
    columns[0].metric("Transactions", f"{len(rows):,}", border=True)
    columns[1].metric("Flagged as fraud", f"{len(flagged):,}", border=True)
    if TARGET_COLUMN in rows:
        frauds = int(rows[TARGET_COLUMN].sum())
        caught = int(flagged[TARGET_COLUMN].sum())
        columns[2].metric("Actual frauds caught", f"{caught:,} of {frauds:,}", border=True)
    st.caption(f"{source}, scored by model v{result.model_version}")

    st.plotly_chart(
        draw_probabilities(rows["fraud_probability"], settings.FRAUD_THRESHOLD),
        key="probabilities",
    )
    st.subheader("Flagged transactions")
    if flagged.empty:
        st.info("No transaction was flagged as fraud.")
    else:
        # Count rows from 1, like the messages about invalid values.
        st.dataframe(flagged.set_axis(flagged.index + 1))
    st.download_button(
        "Download all predictions",
        rows.to_csv(index=False),
        file_name="predictions.csv",
        mime="text/csv",
    )


def show_predict(settings: Settings) -> None:
    """Let the user score a file or sample transactions."""
    st.write(
        f"Score up to {settings.API_MAX_BATCH_ROWS:,} transactions from a file with the columns "
        "Time, V1 to V28 and Amount. A Class column with the real labels is optional."
    )
    st.caption(
        "Scored transactions count as live traffic. A large, unusual file can cause a drift "
        "alert, but the healer does not retrain without matching labels."
    )
    file = st.file_uploader("CSV or Parquet file", type=["csv", "parquet"])
    left, right = st.columns(2)
    score_file = left.button("Score file", type="primary", disabled=file is None, width="stretch")
    score_sample = right.button("Score sample data", width="stretch")

    if score_file or score_sample:
        # The old results must not stay next to a new error.
        st.session_state.pop("result", None)
        try:
            with st.spinner("Scoring"):
                if score_sample:
                    upload = client.load_sample(settings)
                else:
                    upload = client.read_upload(file.name, file.getvalue(), settings)
                st.session_state["result"] = client.predict_batch(upload, settings)
                st.session_state["notes"] = upload.notes
                st.session_state["source"] = "Sample data" if score_sample else file.name
        except (client.UploadError, client.ServiceError) as error:
            st.error(str(error))

    if "result" in st.session_state:
        for note in st.session_state["notes"]:
            st.info(note)
        show_results(st.session_state["result"], st.session_state["source"], settings)


def show_drift_summary(settings: Settings) -> None:
    """Show the result of the latest drift check."""
    summary = client.load_drift_summary(settings)
    if summary is None:
        st.info("There is no drift report yet. The healer writes one at each check.")
        return

    detected = summary["drift_detected"]
    checked = pd.Timestamp(summary["timestamp"]).strftime("%Y-%m-%d %H:%M:%S UTC")
    columns = st.columns(3)
    columns[0].metric("Result", "Drift detected" if detected else "No drift", border=True)
    columns[1].metric(
        "Drifted columns",
        f"{summary['drifted_columns_count']} of {len(summary['column_p_values'])}",
        border=True,
    )
    columns[2].metric("Alert at", f"{summary['threshold']:.0%} of columns", border=True)
    st.caption(
        f"Checked {checked}: {summary['production_rows']:,} recent transactions against "
        f"{summary['reference_rows']:,} reference rows."
    )

    p_values = pd.DataFrame(
        summary["column_p_values"].items(), columns=["column", "p_value"]
    ).sort_values("p_value")
    p_values["drifted"] = p_values["p_value"] <= summary["p_value_threshold"]
    with st.expander("Show columns"):
        st.dataframe(p_values, hide_index=True)


def show_drift_report(settings: Settings) -> None:
    """Show the full report on request, as it is several megabytes."""
    if settings.DRIFT_REPORT_HTML_PATH.exists() and st.toggle("Show the full Evidently report"):
        st.iframe(settings.DRIFT_REPORT_HTML_PATH, height=REPORT_HEIGHT)


def run_simulation(mode: Mode, swap_labels: bool, n_samples: int, settings: Settings) -> None:
    """Send simulated traffic and keep the outcome for the next render."""
    lock = get_simulation_lock()
    if not lock.acquire(blocking=False):
        st.session_state["simulation"] = (False, "Another simulation is still running.")
        return
    try:
        result = simulate(mode, n_samples, settings, swap_labels=swap_labels)
    except SimulationError as error:
        st.session_state["simulation"] = (False, str(error))
    else:
        st.session_state["simulation"] = (
            True,
            f"Sent {result.accepted:,} transactions. The model caught {result.fraud_caught} of "
            f"{result.fraud_rows} frauds. The healer reacts at its next check.",
        )
    finally:
        lock.release()


def show_controls(settings: Settings) -> None:
    """Let the user send simulated traffic and ask for a rollback."""
    st.subheader("Send traffic")
    n_samples = st.slider(
        "Transactions", min_value=500, max_value=5_000, value=settings.UI_SIMULATION_ROWS, step=500
    )
    simulations: tuple[tuple[str, str, Mode, bool], ...] = (
        ("Normal", "Real transactions no model was trained on.", "normal", False),
        ("Drifted", "Shifted transactions with a new kind of fraud.", "drifted", False),
        ("Drifted, wrong labels", "The same, with fraud labels swapped.", "drifted", True),
    )
    for column, (label, description, mode, swap_labels) in zip(
        st.columns(3), simulations, strict=True
    ):
        if column.button(label, width="stretch"):
            with st.spinner("Sending transactions"):
                run_simulation(mode, swap_labels, n_samples, settings)
        column.caption(description)
    if "simulation" in st.session_state:
        succeeded, message = st.session_state["simulation"]
        (st.success if succeeded else st.error)(message)
    st.caption(
        "After the model has healed, drifted traffic is the new normal, so normal traffic "
        "counts as drift."
    )

    st.subheader("Roll back")
    st.write(
        "Return to the previous champion and its data. The healer does this, within seconds "
        "if it is waiting, or after the check it is running."
    )
    confirmed = st.checkbox("Yes, replace the current champion")
    if st.button("Request rollback", disabled=not confirmed):
        try:
            version = request_rollback(settings)
        except (RollbackError, MlflowException) as error:
            st.error(f"The rollback was not requested: {error}")
        else:
            st.success(f"Requested a rollback of v{version}. The Overview tab shows the result.")


def main() -> None:
    """Render the page."""
    st.set_page_config(page_title="Fraud model control center", layout="wide")
    settings = get_settings()
    st.title("Fraud model control center")
    refresh = st.toggle(f"Refresh every {settings.UI_REFRESH_SECONDS:g} seconds")
    interval = settings.UI_REFRESH_SECONDS if refresh else None
    overview, predict, drift, controls = st.tabs(
        ["Overview", "Upload & Predict", "Drift Report", "Demo Controls"]
    )
    with predict:
        show_predict(settings)
    with drift:
        # Fragments refresh without interrupting work in the other tabs.
        st.fragment(show_drift_summary, run_every=interval)(settings)
        show_drift_report(settings)
    with controls:
        show_controls(settings)
    # Last, because the other tabs would otherwise wait for its requests, which take seconds
    # while a service is down.
    with overview:
        st.fragment(show_overview, run_every=interval)(settings)


main()
