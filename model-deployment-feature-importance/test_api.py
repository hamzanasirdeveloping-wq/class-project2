import requests

BASE_URL = "http://127.0.0.1:5000"

def main():
    try:
        response = requests.get(BASE_URL, timeout=10)
        print("GET /:", response.status_code)
        payload = {
            "sepal_length": 5.1, "sepal_width": 3.5,
            "petal_length": 1.4, "petal_width": 0.2
        }
        response = requests.post(BASE_URL + "/predict", json=payload, timeout=10)
        print("POST /predict:", response.status_code, response.json())
        bad = requests.post(BASE_URL + "/predict",
                            json={"sepal_length": "flower"}, timeout=10)
        print("Invalid input test:", bad.status_code, bad.json())
        chart = requests.get(BASE_URL + "/feature-importance", timeout=10)
        print("Feature-importance chart:", chart.status_code)
    except requests.exceptions.ConnectionError:
        print("Flask is not running. In Terminal 1 run: python app.py")
        print("Keep it running, then run python test_api.py in Terminal 2.")

if __name__ == "__main__":
    main()
