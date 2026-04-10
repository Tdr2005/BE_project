import urllib.request
import urllib.parse
import json
import time

BASE_URL = "http://localhost:5000"

def fetch(path, method="GET", data=None):
    url = f"{BASE_URL}{path}"
    req = urllib.request.Request(url, method=method)
    if data:
        json_data = json.dumps(data).encode("utf-8")
        req.add_header("Content-Type", "application/json")
        req.data = json_data
        
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except:
            return e.code, {"error": str(e)}
    except Exception as e:
        return 0, {"error": str(e)}

def test_api():
    print("--- Testing API & DB Connectivity ---")
    
    # 1. Test system status
    status, res = fetch("/api/system/status")
    print(f"1. Status GET        ({status}): DB Alerts = {res.get('db', {}).get('total_alerts', 'ERR')}")
    
    # 2. Test settings GET & POST
    status, res = fetch("/api/settings")
    print(f"2. Settings GET      ({status}): Config Found = {len(res.keys())} keys")
    
    status, res = fetch("/api/settings", method="POST", data={"thresh_weapon": "0.77"})
    print(f"3. Settings POST     ({status}): {res.get('message', res)}")
    
    status, res = fetch("/api/settings")
    print(f"4. Settings Verify   ({status}): thresh_weapon = {res.get('thresh_weapon')}")

    # 3. Test suspects CRUD
    status, res = fetch("/api/suspects", method="POST", data={"name": "Test Script Suspect", "role": 1})
    print(f"5. Suspects POST     ({status}): {res.get('message', res)}")
    suspect_id = res.get("suspect", {}).get("id")

    status, res = fetch("/api/suspects")
    print(f"6. Suspects GET      ({status}): Total Count = {res.get('count')}")

    if suspect_id:
        status, res = fetch(f"/api/suspects/{suspect_id}", method="DELETE")
        print(f"7. Suspects DELETE   ({status}): {res.get('message', res)}")

    # 4. Test Alert History
    status, res = fetch("/api/alert_history?n=1")
    print(f"8. Alert History GET ({status}): Total rows in DB = {res.get('total')}")
    
    print("--- Connectivity Test Complete ---")

if __name__ == "__main__":
    test_api()
