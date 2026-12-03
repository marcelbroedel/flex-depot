"""
End-to-end regression test: the full MPC + postprocessing run of the quick-start example
(2026-02-06 to 2026-02-10, HiGHS) must reproduce the stored KPIs.

The single pass-2 step is the last simulation step: there the terminal energy target is a hard
equality, so that quarter-hour's FCR activation cannot be absorbed by the energy state and
settles via reBAP.
"""

from pathlib import Path

import pandas as pd
import pytest

from flex_dep_opt.config.settings import Settings
from flex_dep_opt.workflows.mpc_workflow import run_mpc
from flex_dep_opt.workflows.postprocessing_workflow import postprocess_mpc_results

REPO_ROOT = Path(__file__).parent.parent
EXAMPLE_TOML = REPO_ROOT / "src/flex_dep_opt/config/settings_quickstart.toml"

# Golden KPI values — update this dict after any intentional model change.
_GOLDEN = {
    # Core economics
    "gross_profit_eur": -121.263,
    "cycling_cost_eur": 248.813,
    "cycling_cost_scheduled_eur": 235.707,
    "cycling_cost_hidden_fcr_eur": 13.106,
    "trading_profit_eur": -111.257,
    "fees_eur": -0.840,
    "fcr_revenue_eur": 193.350,
    "imb_cost_eur": -5.494,
    "fcr_activation_cf_eur": 51.791,
    # Savings vs. uncontrolled charging (S0 reference metered grid-side; charging
    # losses already baked into the flexband column, no extra eta division)
    "total_potential_gross_profit_delta_eur": 288.129,
    # Energy balance
    "net_kwh": -2818.862,
    "sell_kwh": 4125.042,
    "buy_kwh": 6943.904,
    # Grid usage fees (MiSpeL-A11 monthly netting on billable import; energy charge
    # reshapes dispatch, so it is guarded alongside the core economics)
    "grid_fee_energy_eur": 96.557,
    # Integer counts — exact
    "trade_steps": 156,
    "fcr_slots_committed": 10,
    "pass2_steps": 1,
}


@pytest.mark.slow
def test_example_kpis(tmp_path, monkeypatch):
    """Full MPC + postprocessing run produces the expected KPIs."""
    monkeypatch.chdir(REPO_ROOT)

    settings = Settings.from_toml(EXAMPLE_TOML)
    run_dir = run_mpc(settings, run_dir=tmp_path)
    postprocess_mpc_results(settings, run_dir=run_dir)

    kpis = pd.read_csv(tmp_path / "kpis.csv").iloc[0]

    # Integer KPIs: exact
    assert int(kpis["trade_steps"]) == _GOLDEN["trade_steps"]
    assert int(kpis["fcr_slots_committed"]) == _GOLDEN["fcr_slots_committed"]
    assert int(kpis["pass2_steps"]) == _GOLDEN["pass2_steps"]

    # Float KPIs: 0.1 % relative tolerance
    for key in (
        "gross_profit_eur",
        "cycling_cost_eur",
        "cycling_cost_scheduled_eur",
        "cycling_cost_hidden_fcr_eur",
        "trading_profit_eur",
        "fees_eur",
        "fcr_revenue_eur",
        "imb_cost_eur",
        "fcr_activation_cf_eur",
        "total_potential_gross_profit_delta_eur",
        "net_kwh",
        "sell_kwh",
        "buy_kwh",
        "grid_fee_energy_eur",
    ):
        assert float(kpis[key]) == pytest.approx(_GOLDEN[key], rel=1e-3), f"KPI mismatch: {key}"
