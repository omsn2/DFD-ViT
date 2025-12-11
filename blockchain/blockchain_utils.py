# Interact with smart contract

from web3 import Web3
import json
import os

# Connect to local Hardhat blockchain
web3 = Web3(Web3.HTTPProvider("http://127.0.0.1:8545"))

# Replace with your actual deployed contract address
CONTRACT_ADDRESS = "    "

# Replace with a private key of one of the Hardhat/Ganache accounts
PRIVATE_KEY = "0xdf57089febbacf7ba0bc227dafbffa9fc08a93fdc68e1e42411a14efcf23656e"
SENDER_ADDRESS = web3.eth.account.from_key(PRIVATE_KEY).address

# Load ABI
ABI_PATH = os.path.join(os.path.dirname(__file__), "contract_abi.json")
with open(ABI_PATH, 'r') as f:
    abi = json.load(f)

# Load Contract
contract = web3.eth.contract(address=CONTRACT_ADDRESS, abi=abi)

def check_record_exists(file_hash):
    return contract.functions.recordExists(file_hash).call()

def get_record(file_hash):
    return contract.functions.getRecord(file_hash).call()

def add_record(file_hash, ipfs_cid, result, confidence, owner):
    nonce = web3.eth.get_transaction_count(SENDER_ADDRESS)
    txn = contract.functions.addRecord(
        file_hash,
        ipfs_cid,
        result,
        int(confidence),
        owner
    ).build_transaction({
        'from': SENDER_ADDRESS,
        'nonce': nonce,
        'gas': 500000,
        'gasPrice': web3.to_wei('2', 'gwei')
    })

    # Sign and send transaction
    signed_txn = web3.eth.account.sign_transaction(txn, private_key=PRIVATE_KEY)
    tx_hash = web3.eth.send_raw_transaction(signed_txn.raw_transaction)
    receipt = web3.eth.wait_for_transaction_receipt(tx_hash)
    return receipt


if __name__ == "__main__":
    test_hash = "abc123"
    if not check_record_exists(test_hash):
        print("⏳ Adding record...")
        add_record(test_hash, "QmABC...", "FAKE", 85, "user@example.com")
        print("✅ Record added.")
    else:
        print("ℹ️ Already exists.")
    
    record = get_record(test_hash)
    print("🔍 Record:", record)
