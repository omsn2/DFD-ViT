const hre = require("hardhat");

async function main() {
  const Contract = await hre.ethers.getContractFactory("DeepfakeVerification");
  const contract = await Contract.deploy();

  console.log("✅ Contract deployed to:", contract.target);
}

main().catch((error) => {
  console.error("❌ Deployment error:", error);
  process.exitCode = 1;
});
