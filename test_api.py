import requests

url = 'http://127.0.0.1:5000/predict'

clients = [
   {'Age': 42, 'Account_Manager': 0, 'Years': 7.22, 'Num_Sites': 8},
    {'Age': 50, 'Account_Manager': 1, 'Years': 9, 'Num_Sites': 15}
]

for client in clients:
    response = requests.post(url, data=client)

    print('Prediction :', response.json())