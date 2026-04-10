import requests
s = requests.Session()
r = s.post("http://localhost:5000/api/login", json={"username":"admin", "password":"cms2024"})
print("Login:", r.status_code, r.text.strip())

endpoints = [
    "/",
    "/dashboard",
    "/api/system/status",
    "/api/alerts",
    "/api/alert_history",
    "/api/settings",
    "/api/dataset_status"
]
for ep in endpoints:
    resp = s.get("http://localhost:5000" + ep)
    print(ep, "->", resp.status_code)
    if resp.status_code >= 400:
        print("   ", resp.text[:200])
