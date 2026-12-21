"""Weekly upside-spots sheet: the board as a value baseline, plus what changed.

Display only. Nothing here changes a projection or feeds the optimizer; see
``nfl_projections/upside.py`` for what each flag is and what the backtest found.

    python scripts/upside_sheet.py 2026 15
    python scripts/upside_sheet.py 2026 15 --csv FanDuel.csv \\
        --own ~/.local/share/nfl-ownership/own15_fbg.csv --out "Bucky Irving"

Inputs, each optional except the board:
  board      GET /projections/ for the week (latest published run)
  out-set    nflverse injury report Out/Doubtful for the week (Friday's is the
             real one) + ESPN's live feed (OUT/DOUBTFUL) + ``--out`` names for
             news neither feed carries yet (a retirement, a release). ``--out``
             changes who is *available*, never anyone's projection.
  --csv      FanDuel players list: salary, points per $1k, slate filter
  --own      any CSV with a name column and numeric ownership column(s)
The opportunity column: recent targets per game (last 3 team games, "-" =
did not play), carry share for RBs, targets/game in games thrown by the QB
expected to start (LOW n under 3 games), and a teammate back from an absence
who blurs the room. Display only, like everything here.
Writes ~/.local/share/nfl-upside/<season>_w<week>.csv and prints the sheet.
"""
import argparse
import json
import pathlib
import sys
import urllib.request
import warnings

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from nfl_projections import injuries, names, opportunity, upside  # noqa: E402

warnings.filterwarnings("ignore")
API = "https://nfl-api.nickknows.net/projections/"
OUT_DIR = pathlib.Path.home() / ".local/share/nfl-upside"
MIN_BOARD = 4.0


def load_board(season, week):
    req = urllib.request.Request(f"{API}?season={season}&week={week}&limit=2000",
                                 headers={"User-Agent": "nfl-projections"})
    d = pd.DataFrame(json.load(urllib.request.urlopen(req, timeout=60))["data"])
    return d[d.position.isin(upside.POSITIONS)].copy()


def out_set(season, week, use, extra_names):
    """gsis ids that will not play, and where each came from."""
    import nflreadpy as nfl

    src = {}
    try:
        inj = nfl.load_injuries([season]).to_pandas()
        inj = inj[(inj.week == week) & inj.report_status.isin(["Out", "Doubtful"])]
        for pid in inj.gsis_id.dropna():
            src[pid] = "injury report"
    except Exception as exc:                      # feed not published yet
        print(f"(nflverse injury report unavailable: {exc})")
    try:
        espn = injuries.parse_espn_injuries(injuries.fetch_espn_payload(),
                                            injuries.espn_crosswalk())
        for pid in espn[espn.status.isin(["OUT", "DOUBTFUL"])].player_id:
            if pid:
                src.setdefault(pid, "ESPN")
    except Exception as exc:
        print(f"(ESPN feed unavailable: {exc})")
    keys = {names.name_key(n): pid for n, pid in zip(use.name, use.player_id)}
    for n in extra_names:
        pid = keys.get(names.name_key(n))
        if pid is None:
            print(f"--out {n!r}: no player with recent usage by that name")
        else:
            src[pid] = "news (--out)"
    return src


FD_OUT = {"O", "D", "IR", "NA"}


def csv_outs(slate, use):
    """FanDuel's own injury flag (O/D/IR/NA) as an out source: it carries IR
    moves the free feeds miss (Gainwell, 2026 wk15). Matched by name+position."""
    keys = {(names.name_key(n), p): pid
            for n, p, pid in zip(use.name, use.position, use.player_id)}
    hit = slate[slate["Injury Indicator"].isin(FD_OUT)]
    return {keys[k]: "FanDuel CSV" for k in
            zip(hit.Nickname.map(names.name_key), hit.Position) if k in keys}


def game_context(season, week):
    """Game total and implied team total from the schedule. Display only."""
    import nflreadpy as nfl

    s = nfl.load_schedules([season]).to_pandas()
    s = s[(s.week == week) & (s.game_type == "REG")]
    rows = []
    for _, g in s.iterrows():
        tot, spr = g.get("total_line"), g.get("spread_line")   # spread: home favoured +
        for team, opp, sign in ((g.home_team, g.away_team, 1), (g.away_team, g.home_team, -1)):
            imp = (tot / 2 + sign * spr / 2) if pd.notna(tot) and pd.notna(spr) else None
            rows.append({"team": team, "opp": opp, "game_total": tot, "team_total": imp})
    return pd.DataFrame(rows)


def load_own(paths):
    frames = []
    for p in paths:
        o = pd.read_csv(pathlib.Path(p).expanduser())
        ncol = next(c for c in o.columns if c.lower() in ("name", "player", "player_name"))
        num = [c for c in o.columns if c != ncol and pd.api.types.is_numeric_dtype(o[c])]
        stem = pathlib.Path(p).stem
        taken = {c for f in frames for c in f.columns}
        o = o[[ncol] + num].rename(columns={
            ncol: "own_name",
            **{c: (f"own_{c}" if f"own_{c}" not in taken else f"own_{stem}_{c}")
               for c in num}})
        o["_k"] = o.own_name.map(names.name_key)
        frames.append(o.drop(columns="own_name").drop_duplicates("_k"))
    out = None
    for f in frames:
        out = f if out is None else out.merge(f, on="_k", how="outer")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("season", type=int)
    ap.add_argument("week", type=int)
    ap.add_argument("--csv")
    ap.add_argument("--own", nargs="*", default=[])
    ap.add_argument("--out", nargs="*", default=[], help="names known not to play")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()

    board = load_board(a.season, a.week)
    weekly = opportunity.load_weekly([a.season])
    use = upside.usage(weekly, a.season, a.week)
    src = out_set(a.season, a.week, use, a.out)
    slate = None
    if a.csv:
        slate = pd.read_csv(a.csv)
        slate = slate[slate.Position.isin(upside.POSITIONS)]
        for pid, why in csv_outs(slate, use).items():
            src.setdefault(pid, why)
    f = upside.flags(use, src.keys())
    ctx = opportunity.opportunity_context(a.season, a.week, weekly)
    f = f.merge(ctx[["player_id", "volume_td_gap"]], on="player_id", how="left")
    f = f.merge(upside.share_view(weekly, a.season, a.week, src.keys()),
                on="player_id", how="left")

    d = board.merge(f.drop(columns=["team", "position"]), on="player_id", how="left")
    d["flags"] = upside.labels(d)
    d["score"] = upside.upside_score(d)
    d["opportunity"] = [upside.opportunity_note(r) for _, r in d.iterrows()]
    d["out_source"] = d.player_id.map(src)
    gc = game_context(a.season, a.week)
    d = d.merge(gc, on="team", how="left")

    if slate is not None:
        m = names.attach_board(slate, d.reset_index(drop=True),
                               ["player_id"], slate_name="Nickname", slate_team="Team",
                               slate_pos="Position")
        sal = m.dropna(subset=["player_id"]).set_index("player_id")[
            ["Salary", "Injury Indicator"]]
        d = d[d.player_id.isin(sal.index)].join(sal, on="player_id")
        d["pts_per_k"] = d.projected_points / (d.Salary / 1000)
    if a.own:
        d["_k"] = d.player_name.map(names.name_key)
        d = d.merge(load_own(a.own), on="_k", how="left").drop(columns="_k")

    gone = d.out_source.notna()
    show = d[~gone & ((d.projected_points >= MIN_BOARD) | (d.score > 0))].copy()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{a.season}_w{a.week}.csv"
    show.to_csv(path, index=False)

    cols = ["player_name", "team", "opp", "projected_points"]
    cols += ["Salary", "pts_per_k"] if a.csv else []
    cols += [c for c in show.columns if c.startswith("own_")]
    cols += ["team_total", "opportunity", "flags"]
    pd.set_option("display.width", 320, "display.max_colwidth", 90)
    print(f"Board run computed {board.computed_at.max()} | {len(src)} players out "
          f"({pd.Series(src).value_counts().to_dict()})")
    for pos in upside.POSITIONS:
        p = show[show.position == pos].sort_values(
            ["score", "pts_per_k" if a.csv else "projected_points"], ascending=False)
        print(f"\n== {pos}")
        print(p[cols].head(a.top).round(2).to_string(index=False))
    notable = d[gone & (d.projected_points >= MIN_BOARD)]
    if len(notable):
        print("\nOn the board but OUT (board may still carry them):")
        print(notable[["player_name", "team", "position", "projected_points", "out_source"]]
              .to_string(index=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
