import pytest

import app as churn_app


@pytest.fixture
def client():
    churn_app.app.config["TESTING"] = True
    with churn_app.app.test_client() as test_client:
        yield test_client


def test_homepage_renders_prediction_form(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b'action="/predict"' in response.data


def test_predict_returns_non_churn_for_trained_model_profile(client):
    response = client.post(
        "/predict",
        data={"Age": "42", "Account_Manager": "0", "Years": "7.22", "Num_Sites": "8"},
    )

    assert response.status_code == 200
    assert response.get_json() == {"churn_prediction": 0}


def test_predict_returns_churn_for_trained_model_profile(client):
    response = client.post(
        "/predict",
        data={"Age": "50", "Account_Manager": "1", "Years": "9", "Num_Sites": "15"},
    )

    assert response.status_code == 200
    assert response.get_json() == {"churn_prediction": 1}


def test_predict_rejects_missing_input(client):
    response = client.post(
        "/predict",
        data={"Age": "42", "Account_Manager": "1", "Years": "7.22"},
    )

    assert response.status_code == 400
