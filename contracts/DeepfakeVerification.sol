// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract DeepfakeVerification {
    struct VideoRecord {
        string ipfsCid;
        string result;
        uint256 confidence;
        string owner;
        uint256 timestamp;
    }

    mapping(string => VideoRecord) public records;

    function addRecord(
        string memory hash,
        string memory ipfsCid,
        string memory result,
        uint256 confidence,
        string memory owner
    ) public {
        require(bytes(records[hash].ipfsCid).length == 0, "Record already exists");

        records[hash] = VideoRecord({
            ipfsCid: ipfsCid,
            result: result,
            confidence: confidence,
            owner: owner,
            timestamp: block.timestamp
        });
    }

    function getRecord(string memory hash) public view returns (
        string memory ipfsCid,
        string memory result,
        uint256 confidence,
        string memory owner,
        uint256 timestamp
    ) {
        VideoRecord memory r = records[hash];
        return (r.ipfsCid, r.result, r.confidence, r.owner, r.timestamp);
    }

    function recordExists(string memory hash) public view returns (bool) {
        return bytes(records[hash].ipfsCid).length != 0;
    }
}
