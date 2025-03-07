# import requests

# url = "http://127.0.0.1:5000/predict"
# data = {"text": "Your PayPal account has been compromised! Click here to secure: http://scam-link.com"}

# response = requests.post(url, json=data)
# print(response.json())

import requests

url = "http://127.0.0.1:5000/predict"
data = {"text": "Your PayPal account has been compromised! Click here to secure: http://scam-link.com"}

response = requests.post(url, json=data)
print(response.json())
