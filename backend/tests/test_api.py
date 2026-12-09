def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert "x-request-id" in r.headers


def test_model_info(client):
    body = client.get("/api/v1/model").json()
    assert len(body["classes"]) == 10
    assert body["classes"][7] == {"id": 7, "name": "Sneaker"}
    assert body["trained"] is False and body["max_images"] == 32


def test_generate(client):
    r = client.post("/api/v1/generate", json={"count": 6, "class_id": 2, "seed": 42})
    assert r.status_code == 200
    body = r.json()
    assert body["seed"] == 42 and len(body["images"]) == 6
    assert all(img["label"] == "Pullover" for img in body["images"])
    again = client.post("/api/v1/generate", json={"count": 6, "class_id": 2, "seed": 42}).json()
    assert again["images"] == body["images"]


def test_generate_validation(client):
    assert client.post("/api/v1/generate", json={"count": 0}).status_code == 422
    assert client.post("/api/v1/generate", json={"class_id": 10}).status_code == 422
    assert client.post("/api/v1/generate", json={"truncation": 0.1}).status_code == 422
    # Over the server's configured cap (32 in the test settings).
    assert client.post("/api/v1/generate", json={"count": 33}).status_code == 422


def test_interpolate(client):
    payload = {"seed_start": 1, "seed_end": 2, "class_start": 0, "class_end": 5, "steps": 4}
    r = client.post("/api/v1/interpolate", json=payload)
    assert r.status_code == 200
    frames = r.json()["frames"]
    assert len(frames) == 4 and frames[-1]["t"] == 1.0
    assert client.post("/api/v1/interpolate", json={**payload, "steps": 13}).status_code == 422


def test_docs_available(client):
    assert client.get("/api/openapi.json").status_code == 200
