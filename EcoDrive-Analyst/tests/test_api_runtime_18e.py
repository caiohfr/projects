from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from streamlit.testing.v1 import AppTest

from src.vde_app.api_client import EcoDriveApiClient, EcoDriveApiError
from src.vde_app.execution import ApiClientConfig
from test_api_18d_acceptance_hotfix import _canonical_qa_database

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def running_server(database, workdir, *, pythonpath=None, trusted_root=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ)
    # Any accidental legacy lookup would create/read this forbidden global DB.
    forbidden_database = Path(database).parent / "forbidden-global.db"
    env["ECO_DRIVE_DB_PATH"] = str(forbidden_database)
    if pythonpath is not None:
        env["PYTHONPATH"] = str(pythonpath)
    command = [sys.executable, "-m", "src.vde_api.server", "--repository", str(database), "--port", str(port)]
    if trusted_root is not None:
        command.extend(["--trusted-ml-root", str(trusted_root)])
    with (Path(workdir) / f"server-{port}.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=workdir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        config = ApiClientConfig(base_url=f"http://127.0.0.1:{port}", page_size=1)
        try:
            deadline = time.monotonic() + 30
            with EcoDriveApiClient(config) as client:
                while True:
                    assert process.poll() is None, "API process exited before readiness"
                    try:
                        client.health()
                        break
                    except EcoDriveApiError:
                        if time.monotonic() > deadline:
                            pytest.fail("API readiness deadline exceeded")
                        time.sleep(0.1)
            yield config
            assert not forbidden_database.exists(), "Server accessed the global database"
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


@pytest.fixture
def real_api(tmp_path):
    database = _canonical_qa_database(tmp_path / "synthetic.db")
    with sqlite3.connect(database) as connection:
        connection.execute("ALTER TABLE tire_db RENAME COLUMN id TO tire_id")
        connection.execute("ALTER TABLE vde ADD COLUMN rear_tire_id INTEGER")
        connection.execute("UPDATE vde SET front_tire_id=99, rear_tire_id=99, record_origin='SYNTHETIC_QA' WHERE id=1")
    with running_server(database, ROOT, trusted_root=tmp_path / "missing-model") as config:
        yield config


def forbid_client_execution(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("API frontend attempted local repository/calculation access")

    monkeypatch.setattr("sqlite3.connect", forbidden)
    monkeypatch.setattr("src.vde_core.vehicle_demand.load_case.calculate_roadload_load_case", forbidden)
    monkeypatch.setattr("src.vde_core.quick_scenario.resolver.resolve_quick_vehicle_scenario", forbidden)
    monkeypatch.setattr("src.vde_core.quick_scenario.efficiency_resolver.resolve_quick_efficiency_scenario", forbidden)
    monkeypatch.setattr("src.vde_core.fuel_estimation.run_fuel_estimation", forbidden)
    monkeypatch.setattr("src.vde_core.vehicle_demand.engine.calculate_vehicle_demand", forbidden)


def test_real_process_client_isolation_data_quick_load_case_and_powertrain(real_api, monkeypatch):
    forbid_client_execution(monkeypatch)
    with EcoDriveApiClient(real_api) as client:
        for entity in ("vde", "fuelcons", "tire", "component"):
            assert client.list_records(entity)
        result = client.repository_load_case(
            {
                "contract_version": "0.5",
                "baseline_vde_id": 1,
                "analysis_mode": "FIXED_SPEED",
                "fixed_speed": {"speed_kph": 90.0},
            }
        )
        assert result.result.steady_state_points
        quick = client.quick_scenario(
            {
                "source_identity": "fc:11",
                "final_pse_percent": 28.0,
                "pse_provenance": "ML_RECOMMENDATION_ACCEPTED",
                "efficiency_inputs": {"request_ml_recommendation": True},
            }
        )
        assert quick.efficiency.is_ready
        assert quick.efficiency.ml_recommendation.status == "unavailable"
        assert any("artifact" in warning for warning in quick.efficiency.ml_recommendation.warnings)
        powertrain = client.estimate_powertrain(
            {
                "vehicle_features": {"vde_total_mj_per_km": 0.5},
                "powertrain_features": {"fuel_type": "Gasoline", "eta_pt_est": 0.25},
            }
        )
        assert powertrain.capability_status == "executed"
        with pytest.raises(EcoDriveApiError) as error:
            client.repository_load_case({"contract_version": "0.5", "baseline_vde_id": 999})
        assert error.value.status_code == 404


def test_streamlit_api_lab_reuses_all_modes_with_no_local_execution(real_api, monkeypatch):
    monkeypatch.setenv("ECODRIVE_EXECUTION_MODE", "api")
    monkeypatch.setenv("ECODRIVE_API_BASE_URL", real_api.base_url)
    forbid_client_execution(monkeypatch)
    app = AppTest.from_file(str(ROOT / "pages/Roadload_Load_Case_Lab.py")).run(timeout=60)
    assert not app.exception
    for mode in ("Drive Cycle", "Fixed Speed", "Speed Sweep"):
        app.selectbox(key="load_case_analysis_mode").select(mode).run(timeout=60)
        app.button(key="calculate_roadload_load_case").click().run(timeout=60)
        assert not app.exception
        assert not app.error
        assert app.session_state["roadload_load_case_result"].request.baseline_vde_id == 1
        assert app.get("plotly_chart")

    def fail_request(*_args, **_kwargs):
        raise EcoDriveApiError("server_unavailable", "Test server stopped")

    monkeypatch.setattr(EcoDriveApiClient, "repository_load_case", fail_request)
    app.button(key="calculate_roadload_load_case").click().run(timeout=60)
    assert not app.exception
    assert app.error
    assert "roadload_load_case_result" not in app.session_state


def test_streamlit_api_quick_reuses_controls_acceptance_and_readiness(real_api, monkeypatch):
    monkeypatch.setenv("ECODRIVE_EXECUTION_MODE", "api")
    monkeypatch.setenv("ECODRIVE_API_BASE_URL", real_api.base_url)
    forbid_client_execution(monkeypatch)
    app = AppTest.from_string("from src.vde_app.api_workspace import render_api_quick\nrender_api_quick()").run(
        timeout=60
    )
    assert not app.exception
    app.selectbox(key="api_quick_source").select("fc:11").run(timeout=60)
    app.checkbox(key="comparison_quick_pse_fc:11_1_final_enabled").check().run(timeout=60)
    app.number_input(key="comparison_quick_pse_fc:11_1_final_value").set_value(28.0).run(timeout=60)
    next(button for button in app.button if button.label == "Calculate Quick Scenarios").click().run(timeout=60)
    assert not app.exception
    assert not app.error
    assert app.session_state["api_quick_results"][1][1].efficiency.is_ready
    assert app.session_state["api_quick_results"][1][1].efficiency.final_pse_provenance.value == "USER_PROVIDED"
    app.selectbox(key="comparison_quick_pse_fc:11_1_benchmark_select").select("fc:21").run(timeout=60)
    next(button for button in app.button if button.label == "Calculate Quick Scenarios").click().run(timeout=60)
    app.button(key="comparison_quick_pse_fc:11_1_accept_benchmark").click().run(timeout=60)
    next(button for button in app.button if button.label == "Calculate Quick Scenarios").click().run(timeout=60)
    assert not app.exception
    assert app.session_state["api_quick_results"][1][1].efficiency.final_pse_provenance.value == "BENCHMARK_ACCEPTED"
    from src.vde_core.quick_scenario import TireSource

    app.radio(key="comparison_quick_tire_fc:11_1_source").set_value(TireSource.TIRE_DB).run(timeout=60)
    assert app.selectbox(key="comparison_quick_tire_fc:11_1_tire_db_id").value == 99
    next(button for button in app.button if button.label == "Calculate Quick Scenarios").click().run(timeout=60)
    assert not app.exception
    assert not app.error
    assert app.session_state["api_quick_results"][1][1].vehicle.readiness.all_ready


def test_real_process_missing_repository_is_structured(tmp_path):
    missing = tmp_path / "missing.db"
    with running_server(missing, ROOT) as config:
        with EcoDriveApiClient(config) as client:
            with pytest.raises(EcoDriveApiError) as error:
                client.list_records("vde")
            assert error.value.status_code == 503
            assert error.value.code == "repository_unavailable"
    assert not missing.exists()


def test_real_socket_timeout_is_structured():
    class SlowHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            time.sleep(0.2)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with EcoDriveApiClient(
            ApiClientConfig(base_url=f"http://127.0.0.1:{server.server_port}", timeout_seconds=0.03)
        ) as client:
            with pytest.raises(EcoDriveApiError) as error:
                client.health()
            assert error.value.code == "timeout"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_installed_wheel_client_and_real_server_outside_checkout(tmp_path):
    wheel_dir = tmp_path / "wheels"
    installed = tmp_path / "installed"
    outside = tmp_path / "outside"
    outside.mkdir()
    built = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(wheel_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert built.returncode == 0, built.stderr
    wheel = next(wheel_dir.glob("*.whl"))
    install = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--target", str(installed), str(wheel)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert install.returncode == 0, install.stderr
    database = _canonical_qa_database(outside / "synthetic.db")
    with running_server(database, outside, pythonpath=installed, trusted_root=installed) as config:
        script = """
import pathlib, sys, sqlite3, importlib.abc
class NoServerFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'fastapi', 'uvicorn'}:
            raise AssertionError('Client imported server framework: ' + fullname)
sys.meta_path.insert(0, NoServerFramework())
from src.vde_app import api_client
from src.vde_app.api_client import EcoDriveApiClient
from src.vde_app.execution import ApiClientConfig
assert pathlib.Path(api_client.__file__).is_relative_to(pathlib.Path(sys.argv[1]))
assert 'src.vde_api.main' not in sys.modules
sqlite3.connect = lambda *a, **k: (_ for _ in ()).throw(AssertionError('local SQLite'))
with EcoDriveApiClient(ApiClientConfig(base_url=sys.argv[2], page_size=1)) as client:
    assert client.health().status == 'ok'
    assert len(client.list_records('vde')) == 3
    result = client.repository_load_case({'contract_version':'0.5','baseline_vde_id':1})
    assert result.result.baseline_total_profile.time_s
    quick = client.quick_scenario({'source_identity':'fc:11','efficiency_inputs':{'request_ml_recommendation':True}})
    assert quick.efficiency.ml_recommendation.status == 'available', quick.efficiency.ml_recommendation
print('Installed wheel client + server + canonical cycles + trusted ML: PASS')
"""
        env = {**os.environ, "PYTHONPATH": str(installed)}
        result = subprocess.run(
            [sys.executable, "-c", script, str(installed), config.base_url],
            cwd=outside,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
