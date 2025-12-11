# Upload to IPFS, get CID
import requests

def upload_to_ipfs(file_path):
    with open(file_path, 'rb') as f:
        files = {'file': f}
        response = requests.post('http://127.0.0.1:5001/api/v0/add', files=files)
        if response.status_code == 200:
            return response.json()['Hash']
        else:
            raise Exception(f"Failed to upload to IPFS: {response.text}")
