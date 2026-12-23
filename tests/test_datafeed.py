import shutil

import pandas as pd

from volengine.datafeed import update_all


def _cfg_with_copied_data(base_cfg, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(base_cfg.resolve("data/macro"), data / "macro")
    shutil.copy(base_cfg.resolve("data/SP500_full.csv"), data / "SP500_full.csv")
    return base_cfg.copy_with(**{"data.macro_dir": str(data / "macro"),
                                 "data.prices_csv": str(data / "SP500_full.csv"),
                                 "governance.logs_dir": str(tmp_path / "logs")})


def test_appends_new_rows_only(base_cfg, tmp_path):
    cfg = _cfg_with_copied_data(base_cfg, tmp_path)

    def fake(sid):
        if sid == "SP500":
            s = pd.read_csv(cfg["data"]["prices_csv"], parse_dates=["date"]).set_index("date")["close"]
        else:
            s = pd.read_csv(f"{cfg['data']['macro_dir']}/{sid}.csv", parse_dates=[0]).set_index("observation_date")[sid].dropna()
        nxt = s.index.max() + pd.offsets.BDay(1)
        return pd.concat([s, pd.Series([s.iloc[-1]], index=[nxt])]).rename(sid)

    rep = update_all(cfg, fetch=fake)
    assert all(v["status"] == "UPDATED" and v["rows_added"] == 1 for v in rep.values())
    assert all(v["status"] == "UP_TO_DATE" for v in update_all(cfg, fetch=lambda sid: fake(sid).iloc[:-1]).values())


def test_refuses_silent_revision(base_cfg, tmp_path):
    cfg = _cfg_with_copied_data(base_cfg, tmp_path)

    def revised(sid):
        s = pd.read_csv(f"{cfg['data']['macro_dir']}/VIXCLS.csv", parse_dates=[0]).set_index("observation_date")["VIXCLS"].dropna()
        s.iloc[-10] *= 1.2
        return s.rename(sid)

    before = open(f"{cfg['data']['macro_dir']}/VIXCLS.csv").read()
    rep = update_all(cfg, fetch=lambda sid: revised(sid) if sid == "VIXCLS" else (_ for _ in ()).throw(OSError("offline")))
    assert rep["VIXCLS"]["status"] == "REVISION_DETECTED"
    assert rep["SP500"]["status"] == "FETCH_FAILED"
    assert open(f"{cfg['data']['macro_dir']}/VIXCLS.csv").read() == before
