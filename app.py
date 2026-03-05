import os
import re
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
import plotly.graph_objects as go
import streamlit as st




APP_TITLE = "LILA BLACK — Player Journey Visualization Tool"
BASE_DIR = Path(__file__).parent
PLAYER_DATA_DIR = BASE_DIR / "player_data"
MINIMAPS_DIR = BASE_DIR / "minimaps"
MINIMAP_SIZE = 1024  
MAP_CONFIG = {
    "AmbroseValley": {"scale": 900.0, "origin_x": -370.0, "origin_z": -473.0, "minimap": "AmbroseValley_Minimap.png"},
    "GrandRift": {"scale": 581.0, "origin_x": -290.0, "origin_z": -290.0, "minimap": "GrandRift_Minimap.png"},
    "Lockdown": {"scale": 1000.0, "origin_x": -500.0, "origin_z": -500.0, "minimap": "Lockdown_Minimap.jpg"},
}


EVENTS_MOVEMENT = {"Position", "BotPosition"}
EVENTS_KILL = {"Kill", "BotKill"}
EVENTS_DEATH = {"Killed", "BotKilled"}
EVENTS_LOOT = {"Loot"}
EVENTS_STORM = {"KilledByStorm"}

ALL_EVENTS = sorted(list(EVENTS_MOVEMENT | EVENTS_KILL | EVENTS_DEATH | EVENTS_LOOT | EVENTS_STORM))

UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")

#Helper Functions
def is_human_user_id(user_id: str) -> bool:
    """Humans are UUIDs; bots are short numeric ids."""
    if user_id is None:
        return False
    return bool(UUID_RE.match(str(user_id)))


def decode_event_col(series: pd.Series) -> pd.Series:
    """event column may be bytes in parquet; decode to str."""
    def _decode(x):
        if isinstance(x, (bytes, bytearray)):
            try:
                return x.decode("utf-8")
            except Exception:
                return str(x)
        return x
    return series.apply(_decode).astype(str)


def world_to_minimap_px(x: float, z: float, map_id: str) -> Tuple[float, float]:
    """
    README mapping:
      u = (x - origin_x) / scale
      v = (z - origin_z) / scale
      px = u * 1024
      py = (1 - v) * 1024  (flip)
    """
    cfg = MAP_CONFIG[map_id]
    u = (x - cfg["origin_x"]) / cfg["scale"]
    v = (z - cfg["origin_z"]) / cfg["scale"]
    px = u * MINIMAP_SIZE
    py = (1.0 - v) * MINIMAP_SIZE
    return px, py


def clamp_to_image(px: np.ndarray, py: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    px = np.clip(px, 0, MINIMAP_SIZE - 1)
    py = np.clip(py, 0, MINIMAP_SIZE - 1)
    return px, py


def list_day_folders() -> List[str]:
    if not PLAYER_DATA_DIR.exists():
        return []
    return sorted([p.name for p in PLAYER_DATA_DIR.iterdir() if p.is_dir()])


def minimap_path(map_id: str) -> Path:
    return MINIMAPS_DIR / MAP_CONFIG[map_id]["minimap"]


@st.cache_data(show_spinner=False)
def load_day_dataframe(day_folder: str) -> pd.DataFrame:
    """
    Load all parquet files in a given day folder into one dataframe.
    Each file = one player's journey in one match.
    """
    folder = PLAYER_DATA_DIR / day_folder
    if not folder.exists():
        return pd.DataFrame()

    frames = []
    for f in folder.iterdir():
        if not f.is_file():
            continue
        try:
            table = pq.read_table(str(f))
            df = table.to_pandas()
            df["source_file"] = f.name
            frames.append(df)
        except Exception:
            continue

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)

    
    for col in ["user_id", "match_id", "map_id"]:
        if col in out.columns:
            out[col] = out[col].astype(str)

    if "event" in out.columns:
        out["event"] = decode_event_col(out["event"])
    
    # Detect humans vs bots
    out["is_human"] = out["user_id"].apply(is_human_user_id)
    out["is_bot"] = ~out["is_human"]
    
    if "ts" in out.columns:
        out["ts"] = pd.to_datetime(out["ts"], errors="coerce")

    return out


def prepare_match(df_day: pd.DataFrame, match_id: str, map_id: str) -> pd.DataFrame:
    """Filter to a single match + map and compute minimap coords and time offsets."""
    df = df_day[(df_day["match_id"] == match_id) & (df_day["map_id"] == map_id)].copy()
    if df.empty:
        return df


    px, py = world_to_minimap_px_vec(df["x"].to_numpy(), df["z"].to_numpy(), map_id)
    df["px"] = px
    df["py"] = py


    t0 = df["ts"].min()
    df["t_sec"] = (df["ts"] - t0).dt.total_seconds().fillna(0).astype(float)

    
    df = df.sort_values(["t_sec", "user_id"]).reset_index(drop=True)
    return df


def world_to_minimap_px_vec(x: np.ndarray, z: np.ndarray, map_id: str) -> Tuple[np.ndarray, np.ndarray]:
    cfg = MAP_CONFIG[map_id]
    u = (x - cfg["origin_x"]) / cfg["scale"]
    v = (z - cfg["origin_z"]) / cfg["scale"]
    px = u * MINIMAP_SIZE
    py = (1.0 - v) * MINIMAP_SIZE
    return clamp_to_image(px, py)


def add_minimap_background(fig: go.Figure, map_id: str) -> None:
    img_path = minimap_path(map_id)
    if not img_path.exists():
        return

    img = Image.open(img_path).convert("RGBA")
    fig.add_layout_image(
        dict(
            source=img,
            xref="x",
            yref="y",
            x=0,
            y=0,
            sizex=MINIMAP_SIZE,
            sizey=MINIMAP_SIZE,
            sizing="stretch",
            opacity=1.0,
            layer="below",
        )
    )

    
    fig.update_xaxes(range=[0, MINIMAP_SIZE], showgrid=False, zeroline=False, visible=False)
    fig.update_yaxes(range=[MINIMAP_SIZE, 0], showgrid=False, zeroline=False, visible=False)  


def event_symbol(event: str) -> str:
    # Plotly marker symbols: https://plotly.com/python/marker-style/
    if event in EVENTS_KILL:
        return "x"
    if event in EVENTS_DEATH:
        return "circle"
    if event in EVENTS_LOOT:
        return "diamond"
    if event in EVENTS_STORM:
        return "triangle-up"
    return "circle-open"


def build_static_figure(
    df_match: pd.DataFrame,
    map_id: str,
    show_paths: bool,
    show_events: Dict[str, bool],
    show_heatmap: Optional[str],
    heatmap_for: str,
    t_max: Optional[float] = None,
) -> go.Figure:
    """
    Render a single frame (optionally clipped at time t_max).
    - show_events: per category toggles
    - show_heatmap: None or one of {"traffic","kills","deaths"}
    - heatmap_for: "all" / "humans" / "bots"
    """
    fig = go.Figure()
    add_minimap_background(fig, map_id)

    if df_match.empty:
        fig.update_layout(height=720, margin=dict(l=10, r=10, t=40, b=10), title="No data for selection")
        return fig

    df = df_match
    if t_max is not None:
        df = df[df["t_sec"] <= t_max]

   
    if heatmap_for == "humans":
        df_hm = df[df["is_human"]]
    elif heatmap_for == "bots":
        df_hm = df[~df["is_human"]]
    else:
        df_hm = df

    
    if show_heatmap:
        if show_heatmap == "traffic":
            d = df_hm[df_hm["event"].isin(EVENTS_MOVEMENT)]
        elif show_heatmap == "kills":
            d = df_hm[df_hm["event"].isin(EVENTS_KILL)]
        elif show_heatmap == "deaths":
            d = df_hm[df_hm["event"].isin(EVENTS_DEATH | EVENTS_STORM)]
        else:
            d = df_hm

        if not d.empty:
            fig.add_trace(
                go.Histogram2d(
                    x=d["px"],
                    y=d["py"],
                    nbinsx=60,
                    nbinsy=60,
                    showscale=True,
                    opacity=0.55,
                    hoverinfo="skip",
                )
            )

    
    if show_paths:
        move = df[df["event"].isin(EVENTS_MOVEMENT)].copy()
        if not move.empty:
            for is_human, grp_type in [(True, "Human"), (False, "Bot")]:
                g = move[move["is_human"] == is_human]
                if g.empty:
                    continue

                top_users = g["user_id"].value_counts().head(25).index.tolist()
                g = g[g["user_id"].isin(top_users)]

                for uid, ug in g.groupby("user_id"):
                    ug = ug.sort_values("t_sec")
                    fig.add_trace(
                        go.Scatter(
                            x=ug["px"],
                            y=ug["py"],
                            mode="lines",
                            line=dict(width=2),
                            name=f"{grp_type} path",
                            legendgroup=f"path_{grp_type}",
                            showlegend=False,
                            hoverinfo="skip",
                            opacity=0.7 if is_human else 0.45,
                        )
                    )


    def add_event_trace(title: str, d: pd.DataFrame, symbol: str, legendgroup: str, showlegend: bool):
        if d.empty:
            return
        fig.add_trace(
            go.Scatter(
                x=d["px"],
                y=d["py"],
                mode="markers",
                marker=dict(size=9, symbol=symbol, line=dict(width=1)),
                name=title,
                legendgroup=legendgroup,
                showlegend=showlegend,
                customdata=np.stack([d["user_id"], d["t_sec"], d["event"]], axis=1),
                hovertemplate="user=%{customdata[0]}<br>t=%{customdata[1]:.1f}s<br>event=%{customdata[2]}<extra></extra>",
                opacity=0.95,
            )
        )

    bots = df[df["is_bot"]]
    humans = df[~df["is_bot"]]


    if show_events.get("kills", True):
        add_event_trace("Human Kills", humans[humans["event"].isin(EVENTS_KILL)], "x", "kills", True)
        add_event_trace("Bot Kills", bots[bots["event"].isin(EVENTS_KILL)], "x-open", "kills", False)

    if show_events.get("deaths", True):
        add_event_trace("Human Deaths", humans[humans["event"].isin(EVENTS_DEATH)], "circle", "deaths", True)
        add_event_trace("Bot Deaths", bots[bots["event"].isin(EVENTS_DEATH)], "circle-open", "deaths", False)

    if show_events.get("storm", True):
        add_event_trace("Storm Deaths", df[df["event"].isin(EVENTS_STORM)], "triangle-up", "storm", True)

    if show_events.get("loot", True):
        add_event_trace("Loot", df[df["event"].isin(EVENTS_LOOT)], "diamond", "loot", True)

    fig.update_layout(
        height=720,
        margin=dict(l=10, r=10, t=120, b=10),
        title=dict(
        text=f"{map_id} — match replay view",
        x=0.5,
        xanchor="center",
        y=0.98
    ),
        legend=dict(orientation="h", yanchor="top", y=0.95, xanchor="center", x=0.5),
    )
    return fig


def build_animated_figure(
    df_match: pd.DataFrame,
    map_id: str,
    step_seconds: float,
    show_paths: bool,
    show_events: Dict[str, bool],
) -> go.Figure:
    """
    Plotly animation with frames over time.
    Practical approach:
      - Each frame renders up to time t
      - Uses the same rendering logic as static figure
    """
    if df_match.empty:
        return build_static_figure(df_match, map_id, show_paths, show_events, None, "all")

    t_end = float(df_match["t_sec"].max())
    times = np.arange(0, t_end + 1e-9, step_seconds).tolist()
    if len(times) < 2:
        times = [0.0, t_end]

    base = build_static_figure(
        df_match=df_match,
        map_id=map_id,
        show_paths=show_paths,
        show_events=show_events,
        show_heatmap=None,
        heatmap_for="all",
        t_max=times[0],
    )

    frames = []
    for t in times:
        f = build_static_figure(
            df_match=df_match,
            map_id=map_id,
            show_paths=show_paths,
            show_events=show_events,
            show_heatmap=None,
            heatmap_for="all",
            t_max=t,
        )
        frames.append(go.Frame(data=f.data, name=f"{t:.1f}"))

    base.frames = frames
    base.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.01,
                y=0.01,
                xanchor="left",
                yanchor="bottom",
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[
                            None,
                            {
                                "frame": {"duration": int(step_seconds * 1000), "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    ),
                    dict(
                        label="Pause",
                        method="animate",
                        args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.15,
                y=0.01,
                xanchor="left",
                yanchor="bottom",
                len=0.84,
                pad={"b": 10, "t": 10},
                currentvalue={"prefix": "t="},
                steps=[
                    dict(method="animate", args=[[f"{t:.1f}"], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}], label=f"{t:.0f}s")
                    for t in times
                ],
            )
        ],
    )
    return base


#Streamlit UI
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)

# with st.expander("Setup checklist", expanded=False):
#     st.markdown(
#         """
# - Put data in:
#   - `data/player_data/February_10/ ...`
#   - `data/minimaps/AmbroseValley_Minimap.png` etc.
# - Files in player folders have no `.parquet` extension — still valid parquet.
# - This tool uses **x and z** for 2D plotting; **y is elevation**.
# """
#     )

day_folders = list_day_folders()
if not day_folders:
    st.error(f"Could not find day folders at `{PLAYER_DATA_DIR}`. Please place your data there.")
    st.stop()


st.sidebar.header("Filters")
day_folder = st.sidebar.selectbox("Day folder", day_folders, index=0)

df_day = load_day_dataframe(day_folder)
if df_day.empty:
    st.error("No readable parquet files found in this folder.")
    st.stop()

maps_available = sorted(df_day["map_id"].dropna().unique().tolist())
map_id = st.sidebar.selectbox("Map", maps_available, index=0)

df_map = df_day[df_day["map_id"] == map_id].copy()

match_ids = sorted(df_map["match_id"].dropna().unique().tolist())
match_id = st.sidebar.selectbox("Match", match_ids, index=0)

df_match = prepare_match(df_day, match_id=match_id, map_id=map_id)


st.sidebar.header("View options")
mode = st.sidebar.radio("Mode", ["Interactive (slider)", "Animated (Play/Pause)"], index=0)

show_paths = st.sidebar.checkbox("Show paths (movement lines)", value=True)

st.sidebar.subheader("Event markers")
show_events = {
    "kills": st.sidebar.checkbox("Kills", value=True),
    "deaths": st.sidebar.checkbox("Deaths", value=True),
    "storm": st.sidebar.checkbox("Storm deaths", value=True),
    "loot": st.sidebar.checkbox("Loot", value=True),
}

st.sidebar.subheader("Heatmap overlay")
heatmap_type = st.sidebar.selectbox("Heatmap type", ["None", "Traffic", "Kills", "Deaths"], index=0)
heatmap_for = st.sidebar.selectbox("Heatmap for", ["All", "Humans", "Bots"], index=0)
heatmap_map = {"None": None, "Traffic": "traffic", "Kills": "kills", "Deaths": "deaths"}
heatmap_for_map = {"All": "all", "Humans": "humans", "Bots": "bots"}


t_end = float(df_match["t_sec"].max()) if not df_match.empty else 0.0
if mode == "Interactive (slider)":
    st.sidebar.subheader("Timeline")
    t_max = st.sidebar.slider("Show up to time (seconds)", min_value=0.0, max_value=max(t_end, 1.0), value=min(t_end, 60.0), step=1.0)
else:
    st.sidebar.subheader("Animation")
    step_seconds = st.sidebar.slider("Frame step (seconds)", min_value=1.0, max_value=10.0, value=2.0, step=1.0)


c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Day", day_folder)
with c2:
    st.metric("Map", map_id)
with c3:
    st.metric("Match", match_id.split(".")[0])
with c4:
    humans_count = df_match["is_human"].sum() if not df_match.empty else 0
    bots_count = (~df_match["is_human"]).sum() if not df_match.empty else 0
    st.metric("Rows (human/bot)", f"{int(humans_count)}/{int(bots_count)}")


left, right = st.columns([3, 1], gap="large")

with left:
    if df_match.empty:
        st.warning("No data for this selection.")
    else:
        if mode == "Interactive (slider)":
            fig = build_static_figure(
                df_match=df_match,
                map_id=map_id,
                show_paths=show_paths,
                show_events=show_events,
                show_heatmap=heatmap_map[heatmap_type],
                heatmap_for=heatmap_for_map[heatmap_for],
                t_max=t_max,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            fig = build_animated_figure(
                df_match=df_match,
                map_id=map_id,
                step_seconds=float(step_seconds),
                show_paths=show_paths,
                show_events=show_events,
            )
            st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Quick insights")
    if not df_match.empty:
        vc = df_match["event"].value_counts().to_frame("count")
        st.dataframe(vc, use_container_width=True, height=280)


        move = df_match[df_match["event"].isin(EVENTS_MOVEMENT)]
        if not move.empty:
            grid = 16
            gx = (move["px"] / (MINIMAP_SIZE / grid)).astype(int).clip(0, grid - 1)
            gy = (move["py"] / (MINIMAP_SIZE / grid)).astype(int).clip(0, grid - 1)
            occ = pd.crosstab(gy, gx)
            coverage = (occ > 0).sum().sum() / (grid * grid)
            st.metric("Movement coverage (proxy)", f"{coverage*100:.1f}%")
        else:
            st.metric("Movement coverage (proxy)", "n/a")

    st.subheader("Debug / Data peek")
    st.write("Sample rows:")
    st.dataframe(df_match.head(20), use_container_width=True, height=260)