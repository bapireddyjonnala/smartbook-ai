from fastapi.testclient import TestClient


def test_ui_pages_and_static_assets_render(client: TestClient) -> None:
    pages = {
        "/": "Instant, Conflict-Free Appointments",
        "/login": "Welcome back",
        "/my-bookings": "My Bookings",
        "/owner": "Owner Command Center",
    }
    for path, expected_text in pages.items():
        resp = client.get(path)
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert expected_text in resp.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "--primary" in css.text
    assert 'data-theme="dark"' in css.text
