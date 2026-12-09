import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

import prepare_vercel
from classifier import load_deployed, predict
from vercel_demo.api.predict import handler


@pytest.fixture
def inference_server():
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def post(port, body, content_type="application/json"):
    with_connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        with_connection.request("POST", "/api/predict", body=body, headers={"Content-Type": content_type})
        response = with_connection.getresponse()
        return response.status, response.getheader("Cache-Control"), json.load(response)
    finally:
        with_connection.close()


def test_http_predictions_match_the_local_classifier(inference_server):
    model, policy, _ = load_deployed()
    cases = [
        ("The campus Wi-Fi keeps disconnecting and the network login page will not load on my laptop.", "Technical Support"),
        ("My hostel gateway request is stuck.", "Manual Review"),
    ]
    for ticket, expected in cases:
        status, cache, actual = post(inference_server, json.dumps({"text": ticket}))
        assert status == 200
        assert cache == "no-store"
        assert actual["decision"] == expected
        assert actual == json.loads(json.dumps(predict(model, ticket, policy)))


@pytest.mark.parametrize(("body", "content_type", "status"), [
    ('{"text":" "}', "application/json", 400),
    ('{"text":[]}', "application/json", 400),
    ("{", "application/json", 400),
    ("text", "text/plain", 415),
    (json.dumps({"text": "x" * 3001}), "application/json", 400),
    (json.dumps({"text": "x" * 40000}), "application/json", 413),
])
def test_http_rejects_invalid_input(inference_server, body, content_type, status):
    returned, cache, reply = post(inference_server, body, content_type)
    assert returned == status
    assert cache == "no-store"
    assert "error" in reply


def test_deployment_exports_only_public_dataset_and_selected_model(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_vercel, "STAGE", tmp_path)
    staged = prepare_vercel.stage()
    public = staged / "public"
    evidence = json.loads((public / "evidence.json").read_text())
    dataset = json.loads((public / "dataset.json").read_text())
    assert len(dataset["tickets"]) == 800
    assert {row["split"] for row in dataset["tickets"]} == {"train", "validation", "test"}
    assert evidence["external"]["routing"]["total"] == 50
    assert "text" not in evidence["external"]
    assert "23BCE10482" not in (public / "evidence.json").read_text()
    assert sorted(p.name for p in (staged / "models").iterdir()) == [
        f'{evidence["report"]["selected_model"]}.joblib',
    ]
    assert not list(staged.rglob("complaints.csv"))
